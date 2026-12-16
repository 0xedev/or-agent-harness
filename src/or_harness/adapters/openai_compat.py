"""Zero-dependency OpenAI-compatible HTTP adapter (Groq, OpenRouter, DeepSeek, OpenAI, vLLM)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from .base import ModelResponse


class OpenAICompatibleAdapter:
    """
    Executes chat completions against any OpenAI-compatible `/chat/completions` API
    (Groq, OpenRouter, DeepSeek, OpenAI, local vLLM/Ollama) using Python stdlib only.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        cost_per_1m_in_by_model: Optional[Dict[str, float]] = None,
        cost_per_1m_out_by_model: Optional[Dict[str, float]] = None,
        extra_body_by_model: Optional[Dict[str, Dict[str, Any]]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        max_retries: int = 4,
        timeout_sec: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.cost_per_1m_in = dict(cost_per_1m_in_by_model or {})
        self.cost_per_1m_out = dict(cost_per_1m_out_by_model or {})
        self.extra_body_by_model = dict(extra_body_by_model or {})
        self.extra_headers = dict(extra_headers or {})
        self.max_retries = max(1, max_retries)
        self.timeout_sec = timeout_sec

    def _estimate_cost(self, model_id: str, p_tok: int, c_tok: int) -> float:
        cin = self.cost_per_1m_in.get(model_id, 0.0)
        cout = self.cost_per_1m_out.get(model_id, 0.0)
        return (p_tok / 1_000_000.0) * cin + (c_tok / 1_000_000.0) * cout

    def complete(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 380,
    ) -> ModelResponse:
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        body: Dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if model_id in self.extra_body_by_model:
            body.update(self.extra_body_by_model[model_id])

        encoded = json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "or-agent-harness/0.4",
        }
        headers.update(self.extra_headers)

        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    elapsed = time.perf_counter() - t0
                    data = json.loads(resp.read().decode("utf-8"))
                    msg = data["choices"][0]["message"]
                    content = (msg.get("content") or "").strip()
                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens", 0))
                    c_tok = int(usage.get("completion_tokens", 0))
                    cost = self._estimate_cost(model_id, p_tok, c_tok)
                    return ModelResponse(
                        ok=True,
                        model_id=model_id,
                        content=content,
                        elapsed_sec=elapsed,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        cost_usd=cost,
                    )
            except urllib.error.HTTPError as exc:
                elapsed = time.perf_counter() - t0
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="ignore")[:240]
                except Exception:
                    pass
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                is_daily_cap = "per day" in err_body.lower() or "rpd" in err_body.lower()
                if (
                    exc.code in (429, 500, 502, 503, 504)
                    and not is_daily_cap
                    and attempt < self.max_retries - 1
                ):
                    wait_s = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else (2.5 * (attempt + 1))
                    time.sleep(min(20.0, max(1.0, wait_s)))
                    continue
                return ModelResponse(
                    ok=False,
                    model_id=model_id,
                    content="",
                    elapsed_sec=elapsed,
                    error=f"http_{exc.code}: {err_body or exc.reason}",
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                if attempt < self.max_retries - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return ModelResponse(
                    ok=False,
                    model_id=model_id,
                    content="",
                    elapsed_sec=elapsed,
                    error=str(exc)[:300],
                )
        return ModelResponse(
            ok=False, model_id=model_id, content="", elapsed_sec=0.0, error="max_retries_exceeded"
        )
