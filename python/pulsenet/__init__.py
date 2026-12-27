"""PulseNet Python SDK — zero-dependency native Blood 1.58-bit BitLinear ctypes bridge + Neural Lab HTTP client."""

from .bridge import PulseBridge, bitlinear_dot, blake3_256, pack_trits, state_bytes, unpack_trits, version_abi
from .client import PulseClient

__all__ = [
    "PulseBridge",
    "PulseClient",
    "bitlinear_dot",
    "blake3_256",
    "pack_trits",
    "state_bytes",
    "unpack_trits",
    "version_abi",
]
__version__ = "0.2.0"
