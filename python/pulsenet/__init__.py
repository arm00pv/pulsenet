"""PulseNet Python SDK — zero-dependency native Blood 1.58-bit BitLinear + Multimodal FSQ Codec ctypes bridge."""

from .bridge import (
    PulseBridge,
    bitlinear_dot,
    blake3_256,
    encode_audio_fsq,
    encode_audio_spectral_fsq,
    encode_image_fsq,
    encode_rgb_fsq,
    pack_trits,
    state_bytes,
    unpack_trits,
    version_abi,
)
from .client import PulseClient

__all__ = [
    "PulseBridge",
    "PulseClient",
    "bitlinear_dot",
    "blake3_256",
    "encode_audio_fsq",
    "encode_audio_spectral_fsq",
    "encode_image_fsq",
    "encode_rgb_fsq",
    "pack_trits",
    "state_bytes",
    "unpack_trits",
    "version_abi",
]
__version__ = "1.1.0"
