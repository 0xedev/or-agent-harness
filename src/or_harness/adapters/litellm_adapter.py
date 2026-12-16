"""LiteLLM adapter for routing across 100+ providers without adding core dependencies."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from .base import ModelResponse


class LiteLLMAdapter:
    """
    Production adapter wrapping `litellm.completion`.

    `litellm` is imported lazily so `or-agent-harness` remains zero-dependency unless
    you choose to run workflows through LiteLLM (`pip install litellm`).
    """

    def __init__(
        self,
        completion_fn: Optional[Callable[..., Any]] = None,
        cost_fn: Optional[Callable[[Any], float]] = None,
        extra_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        self._completion_fn = completion_fn
        self._cost_fn = cost_fn
        self._extra_kwargs = dict(extra_kwargs or {})

    def _resolve_fns(self) -> tuple[Callable[..., Any], Optional[Callable[[Any], float]]]:
        if self._completion_fn is not None:
            return self._completion_fn, self._cost_fn
        try:
            import litellm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "LiteLLMAdapter requires `litellm`. Install with: pip install litellm"
            ) from exc
        return litellm.completion, getattr(litellm, "completion_cost", None)

    def complete(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ModelResponse:
        comp_fn, cost_fn = self._resolve_fns()
        t0 = time.perf_counter()
        try:
            resp = comp_fn(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                **self._extra_kwargs,
            )
            elapsed = time.perf_counter() - t0
            choices = resp.get("choices") if isinstance(resp, dict) else getattr(resp, "choices", [])
            msg = choices[0]["message"] if isinstance(choices[0], dict) else choices[0].message
            content = (msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")) or ""

            usage = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
            if isinstance(usage, dict):
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
            elif usage is not None:
                p_tok = int(getattr(usage, "prompt_tokens", 0))
                c_tok = int(getattr(usage, "completion_tokens", 0))
            else:
                p_tok = c_tok = 0

            cost_usd = 0.0
            if cost_fn is not None:
                try:
                    cost_usd = float(cost_fn(completion_response=resp))
                except TypeError:
                    try:
                        cost_usd = float(cost_fn(resp))
                    except Exception:
                        cost_usd = 0.0
                except Exception:
                    cost_usd = 0.0

            return ModelResponse(
                ok=True,
                model_id=model_id,
                content=str(content).strip(),
                elapsed_sec=elapsed,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=cost_usd,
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
