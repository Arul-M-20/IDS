"""Ollama local REST API client (no paid APIs required)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests

from config import OLLAMA_BASE_URL, OLLAMA_REQUEST_TIMEOUT

OLLAMA_INSTALL_INSTRUCTIONS = """
### Ollama Setup Instructions (Local & Free)

1. **Install Ollama:**
   - Windows / macOS: Download from https://ollama.com/download
   - Linux: `curl -fsSL https://ollama.com/install.sh | sh`
2. **Start the Ollama service** (usually runs automatically on port 11434):
   ```bash
   ollama serve
   ```
3. **Pull open-source models for comparative evaluation:**
   ```bash
   ollama pull gemma2:2b
   ollama pull llama3.2:3b
   ```
   *(Larger options if GPU/VRAM permits: `gemma2:9b`, `gemma3:4b`, `llama3.1:8b`)*
4. **Verify installed models:**
   ```bash
   ollama list
   ```
"""


class OllamaClient:
    """Thin client for interacting with a locally running Ollama server."""

    def __init__(self, base_url: str = OLLAMA_BASE_URL, timeout: int = OLLAMA_REQUEST_TIMEOUT) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = int(timeout)

    def check_connection(self) -> Dict[str, Any]:
        """Check whether Ollama server is reachable and list pulled models."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
            return {
                "connected": True,
                "base_url": self.base_url,
                "models": sorted(models),
                "error": None,
            }
        except requests.RequestException as exc:
            return {
                "connected": False,
                "base_url": self.base_url,
                "models": [],
                "error": f"Could not reach Ollama at {self.base_url}: {exc}",
            }

    def is_model_available(self, model_name: str) -> bool:
        status = self.check_connection()
        if not status["connected"]:
            return False
        target = model_name.strip().lower()
        return any(m.lower() == target or m.lower().startswith(target.split(":")[0]) for m in status["models"])

    def find_matching_models(self, family: str) -> List[str]:
        """Return installed models matching a family prefix ('gemma' or 'llama')."""
        status = self.check_connection()
        if not status["connected"]:
            return []
        fam = family.strip().lower()
        return [m for m in status["models"] if fam in m.lower()]

    def generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 200,
    ) -> Dict[str, Any]:
        """Send a generation request to Ollama and measure wall-clock latency."""
        url = f"{self.base_url}/api/generate"
        body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
            },
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(url, json=body, timeout=self.timeout)
            latency_sec = time.perf_counter() - t0
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "response": "",
                    "latency_sec": latency_sec,
                    "error": f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}",
                }
            data = resp.json()
            return {
                "ok": True,
                "response": data.get("response", ""),
                "latency_sec": latency_sec,
                "eval_count": data.get("eval_count"),
                "prompt_eval_count": data.get("prompt_eval_count"),
                "error": None,
            }
        except requests.RequestException as exc:
            return {
                "ok": False,
                "response": "",
                "latency_sec": time.perf_counter() - t0,
                "error": str(exc),
            }

    @staticmethod
    def get_install_instructions() -> str:
        return OLLAMA_INSTALL_INSTRUCTIONS
