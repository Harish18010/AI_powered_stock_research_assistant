from __future__ import annotations

import time

import requests

from . import config


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self) -> None:
        self.provider = "gemini" if config.env("GEMINI_API_KEY") else "none"

    @property
    def available(self) -> bool:
        return self.provider == "gemini"

    @property
    def model(self) -> str:
        return config.env("GEMINI_MODEL", "gemini-2.0-flash") if self.available else "none"

    def generate(self, system: str, user: str, max_tokens: int = 4096) -> str:
        if not self.available:
            raise LLMError("No LLM configured (set GEMINI_API_KEY).")
        last: Exception | None = None
        for attempt in range(3):
            try:
                return self._call(system, user, max_tokens)
            except requests.HTTPError as e:
                last = e
                if e.response is not None and e.response.status_code not in (429, 500, 502, 503, 504):
                    break
            except requests.RequestException as e:
                last = e
            time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"LLM request failed: {last}")

    def _call(self, system: str, user: str, max_tokens: int) -> str:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": config.env("GEMINI_API_KEY")},
            json={"systemInstruction": {"parts": [{"text": system}]},
                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                  "generationConfig": {"temperature": 0.1, "maxOutputTokens": max_tokens}},
            timeout=60,
        )
        r.raise_for_status()
        candidate = r.json()["candidates"][0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        reason = candidate.get("finishReason", "")
        if not text:
            raise LLMError(f"Empty response from model (finishReason={reason or 'unknown'})")
        if reason == "MAX_TOKENS":
            text += "\n\n(This answer was cut off by the output length limit.)"
        return text