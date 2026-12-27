"""Zero-dependency ctypes bridge to native Blood `pulsenet.dll` / `libpulsenet.so` / `libpulsenet.dylib`."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import List, Optional


def _default_lib_candidates() -> list[Path]:
    sysname = platform.system().lower()
    if sysname == "windows":
        names = ["pulsenet.dll"]
    elif sysname == "darwin":
        names = ["libpulsenet.dylib", "pulsenet.dylib"]
    else:
        names = ["libpulsenet.so", "pulsenet.so"]

    here = Path(__file__).resolve()
    roots = [here.parents[2] / "dist", Path.cwd() / "dist"]
    if sysname == "windows":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            roots.append(Path(local_app) / "Programs" / "ZapD" / "bin")
            roots.append(Path(local_app) / "Programs" / "PulseNet" / "bin")

    env_override = os.environ.get("PULSENET_LIB_PATH")
    cands: list[Path] = []
    if env_override:
        cands.append(Path(env_override))
    for r in roots:
        for n in names:
            cands.append(r / n)
    return cands


class PulseBridge:
    """In-process native Blood 1.58-bit BitLinear & BLAKE3 FFI bridge."""

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        if lib_path is not None:
            resolved = Path(lib_path)
        else:
            resolved = next((p for p in _default_lib_candidates() if p.exists()), None)
            if resolved is None:
                raise FileNotFoundError(
                    "Could not locate pulsenet shared library. Build with "
                    "`blood build pulsenet --emit cdylib -o dist/pulsenet.dll` or set PULSENET_LIB_PATH."
                )
        self.lib_path = resolved
        self._lib = ctypes.CDLL(str(resolved))

        self._lib.pulsenet_version_abi.argtypes = []
        self._lib.pulsenet_version_abi.restype = ctypes.c_uint32

        self._lib.pulsenet_state_bytes.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self._lib.pulsenet_state_bytes.restype = ctypes.c_uint64

        self._lib.pulsenet_pack_trits.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_pack_trits.restype = ctypes.c_uint64

        self._lib.pulsenet_unpack_trits.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_unpack_trits.restype = ctypes.c_uint64

        self._lib.pulsenet_bitlinear_dot.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        self._lib.pulsenet_bitlinear_dot.restype = ctypes.c_float

        self._lib.pulsenet_blake3_256.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_blake3_256.restype = ctypes.c_uint64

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

        self._lib.pulsenet_encode_audio_spectral_fsq.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_encode_audio_spectral_fsq.restype = ctypes.c_uint64

    def version_abi(self) -> int:
        return int(self._lib.pulsenet_version_abi())

    def state_bytes(self, n_layers: int, d_model: int, n_heads: int = 4) -> int:
        return int(self._lib.pulsenet_state_bytes(int(n_layers), int(d_model), int(n_heads)))

    def pack_trits(self, trits: List[int]) -> bytes:
        n = len(trits)
        in_arr = (ctypes.c_int8 * max(n, 1))(*trits)
        cap = (n + 3) // 4 + 1
        out_arr = (ctypes.c_uint8 * cap)()
        written = int(self._lib.pulsenet_pack_trits(in_arr, n, out_arr, cap))
        return bytes(out_arr[:written])

    def unpack_trits(self, packed: bytes, count: int) -> List[int]:
        in_arr = (ctypes.c_uint8 * max(len(packed), 1))(*packed)
        out_arr = (ctypes.c_int8 * max(count, 1))()
        written = int(self._lib.pulsenet_unpack_trits(in_arr, len(packed), int(count), out_arr, count))
        return [int(out_arr[i]) for i in range(written)]

    def bitlinear_dot(self, packed_row: bytes, x: List[float], scale: float = 1.0) -> float:
        p_arr = (ctypes.c_uint8 * max(len(packed_row), 1))(*packed_row)
        x_arr = (ctypes.c_float * max(len(x), 1))(*x)
        return float(self._lib.pulsenet_bitlinear_dot(p_arr, len(packed_row), x_arr, len(x), float(scale)))

    def blake3_256(self, payload: bytes) -> bytes:
        out_arr = (ctypes.c_uint8 * 32)()
        self._lib.pulsenet_blake3_256(payload, len(payload), out_arr, 32)
        return bytes(out_arr[:32])

    def encode_image_fsq(self, pixels: List[int] | bytes, width: int, height: int, patch_size: int = 8) -> List[int]:
        p = max(2, int(patch_size))
        n = len(pixels)
        in_arr = (ctypes.c_uint8 * max(n, 1))(*pixels)
        cap = max(1, (int(width) // p) * (int(height) // p))
        out_arr = (ctypes.c_uint32 * cap)()
        written = int(self._lib.pulsenet_encode_image_fsq(in_arr, n, int(width), int(height), p, out_arr, cap))
        return [int(out_arr[i]) for i in range(written)]

    def encode_audio_fsq(self, samples: List[float], frame_size: int = 320) -> List[int]:
        fs = max(16, int(frame_size))
        n = len(samples)
        in_arr = (ctypes.c_float * max(n, 1))(*samples)
        cap = max(1, n // fs)
        out_arr = (ctypes.c_uint32 * cap)()
        written = int(self._lib.pulsenet_encode_audio_fsq(in_arr, n, fs, out_arr, cap))
        return [int(out_arr[i]) for i in range(written)]

    def encode_rgb_fsq(self, rgb: List[int] | bytes, width: int, height: int, patch_size: int = 8) -> List[int]:
        p = max(2, int(patch_size))
        n = len(rgb)
        in_arr = (ctypes.c_uint8 * max(n, 1))(*rgb)
        cap = max(1, (int(width) // p) * (int(height) // p))
        out_arr = (ctypes.c_uint32 * cap)()
        written = int(self._lib.pulsenet_encode_rgb_fsq(in_arr, n, int(width), int(height), p, out_arr, cap))
        return [int(out_arr[i]) for i in range(written)]

    def encode_audio_spectral_fsq(self, samples: List[float], frame_size: int = 320) -> List[int]:
        fs = max(16, int(frame_size))
        n = len(samples)
        in_arr = (ctypes.c_float * max(n, 1))(*samples)
        cap = max(2, (n // fs) * 2)
        out_arr = (ctypes.c_uint32 * cap)()
        written = int(self._lib.pulsenet_encode_audio_spectral_fsq(in_arr, n, fs, out_arr, cap))
        return [int(out_arr[i]) for i in range(written)]


_DEFAULT_BRIDGE: Optional[PulseBridge] = None


def _bridge() -> PulseBridge:
    global _DEFAULT_BRIDGE
    if _DEFAULT_BRIDGE is None:
        _DEFAULT_BRIDGE = PulseBridge()
    return _DEFAULT_BRIDGE


def version_abi() -> int:
    return _bridge().version_abi()


def state_bytes(n_layers: int, d_model: int, n_heads: int = 4) -> int:
    return _bridge().state_bytes(n_layers, d_model, n_heads)


def pack_trits(trits: List[int]) -> bytes:
    return _bridge().pack_trits(trits)


def unpack_trits(packed: bytes, count: int) -> List[int]:
    return _bridge().unpack_trits(packed, count)


def bitlinear_dot(packed_row: bytes, x: List[float], scale: float = 1.0) -> float:
    return _bridge().bitlinear_dot(packed_row, x, scale)


def blake3_256(payload: bytes) -> bytes:
    return _bridge().blake3_256(payload)


def encode_image_fsq(pixels: List[int] | bytes, width: int, height: int, patch_size: int = 8) -> List[int]:
    return _bridge().encode_image_fsq(pixels, width, height, patch_size)


def encode_audio_fsq(samples: List[float], frame_size: int = 320) -> List[int]:
    return _bridge().encode_audio_fsq(samples, frame_size)


def encode_rgb_fsq(rgb: List[int] | bytes, width: int, height: int, patch_size: int = 8) -> List[int]:
    return _bridge().encode_rgb_fsq(rgb, width, height, patch_size)


def encode_audio_spectral_fsq(samples: List[float], frame_size: int = 320) -> List[int]:
    return _bridge().encode_audio_spectral_fsq(samples, frame_size)
