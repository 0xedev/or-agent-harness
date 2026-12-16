"""Cloudflare Workers AI adapter (REST API or local `cf` CLI, zero extra deps)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import Optional

from .base import ModelResponse

NEURON_USD_PER_1K = 0.011


class CloudflareWorkersAIAdapter:
    """
    Executes chat completions on Cloudflare Workers AI.

    Supports two zero-dependency transports:
      - `mode="rest"`: Direct HTTPS POST to Cloudflare Workers AI REST endpoint
        using `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`.
      - `mode="cli"`: Uses an authenticated local `cf` CLI (`cf ai run`).
      - `mode="auto"` (default): Uses REST if env vars are present, else `cf` CLI.
    """

    def __init__(
        self,
        mode: str = "auto",
        account_id: Optional[str] = None,
        api_token: Optional[str] = None,
        max_retries: int = 3,
        timeout_sec: float = 90.0,
    ) -> None:
        self.account_id = account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        self.api_token = api_token or os.environ.get("CLOUDFLARE_API_TOKEN", "")
        if mode == "auto":
            self.mode = "rest" if (self.account_id and self.api_token) else "cli"
        else:
            self.mode = mode
        self.max_retries = max(1, max_retries)
        self.timeout_sec = timeout_sec

    @staticmethod
    def _parse_payload(model_id: str, data: dict, elapsed: float) -> ModelResponse:
        # REST wraps result under {"result": ...}; `cf ai run` returns top-level dict
        body = data.get("result", data) if isinstance(data, dict) else {}
        content = ""
        if isinstance(body, dict):
            if body.get("choices"):
                content = body["choices"][0]["message"].get("content") or ""
            elif "response" in body:
                resp = body["response"]
                content = json.dumps(resp) if isinstance(resp, (dict, list)) else str(resp)
            usage = body.get("usage") or {}
        else:
            usage = {}

        neurons = float(usage.get("neurons", 0.0))
        cost_usd = (neurons / 1000.0) * NEURON_USD_PER_1K if neurons > 0 else 0.0
        return ModelResponse(
            ok=True,
            model_id=model_id,
            content=content.strip(),
            elapsed_sec=elapsed,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            cost_usd=cost_usd,
            neurons=neurons,
        )

    def _complete_rest(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> ModelResponse:
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}"
            f"/ai/run/{model_id}"
        )
        payload = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")

        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.api_token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    elapsed = time.perf_counter() - t0
                    data = json.loads(resp.read().decode("utf-8"))
                    return self._parse_payload(model_id, data, elapsed)
            except urllib.error.HTTPError as exc:
                elapsed = time.perf_counter() - t0
                if exc.code in (429, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                return ModelResponse(
                    ok=False,
                    model_id=model_id,
                    content="",
                    elapsed_sec=elapsed,
                    error=f"http_{exc.code}: {exc.reason}",
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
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

    def _complete_cli(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> ModelResponse:
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as tf:
            json.dump(payload, tf)
            tmp_path = tf.name

        cf_bin = "cf.cmd" if os.name == "nt" else "cf"
        try:
            for attempt in range(self.max_retries):
                t0 = time.perf_counter()
                proc = subprocess.run(
                    [cf_bin, "ai", "run", model_id, "--body", f"@{tmp_path}", "-q"],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                )
                elapsed = time.perf_counter() - t0
                if proc.returncode != 0:
                    err_txt = (proc.stderr or proc.stdout).strip()
                    if ("429" in err_txt or "rate limit" in err_txt.lower()) and attempt < self.max_retries - 1:
                        time.sleep(5.0 * (attempt + 1))
                        continue
                    return ModelResponse(
                        ok=False,
                        model_id=model_id,
                        content="",
                        elapsed_sec=elapsed,
                        error=err_txt[:300],
                    )
                data = json.loads(proc.stdout)
                return self._parse_payload(model_id, data, elapsed)
            return ModelResponse(
                ok=False,
                model_id=model_id,
                content="",
                elapsed_sec=0.0,
                error="max_retries_exceeded",
            )
        except Exception as exc:
            return ModelResponse(
                ok=False,
                model_id=model_id,
                content="",
                elapsed_sec=0.0,
                error=str(exc)[:300],
            )
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    def complete(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ModelResponse:
        if self.mode == "rest":
            return self._complete_rest(model_id, system_prompt, user_prompt, temperature, max_tokens)
        return self._complete_cli(model_id, system_prompt, user_prompt, temperature, max_tokens)
