"""Zero-dependency HTTP client for a live `pulsenet serve` Neural Lab & ZapD /v1/draft endpoint."""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List, Optional


class PulseClient:
    """Thin stdlib-only HTTP/1.1 client for PulseNet (`/v1/train`, `/v1/generate`, `/v1/draft`)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8795", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _req(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Connection": "close"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> Dict[str, Any]:
        return self._req("GET", "/health")

    def stats(self) -> Dict[str, Any]:
        return self._req("GET", "/stats")

    def train(self, text: str, epochs: int = 25, lr: float = 0.4) -> Dict[str, Any]:
        return self._req("POST", "/v1/train", {"text": text, "epochs": epochs, "lr": lr})

    def generate(self, prompt: str, max_tokens: int = 48, ternary: bool = True) -> Dict[str, Any]:
        return self._req("POST", "/v1/generate", {"prompt": prompt, "max_tokens": max_tokens, "ternary": ternary})

    def draft(self, tokens: List[int], k: int = 8, ternary: bool = True) -> Dict[str, Any]:
        return self._req("POST", "/v1/draft", {"tokens": tokens, "k": k, "ternary": ternary})
