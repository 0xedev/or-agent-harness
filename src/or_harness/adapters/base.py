"""Provider-agnostic adapter protocol for executing LLM steps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ModelResponse:
    """Normalized inference response returned by any ModelAdapter."""

    ok: bool
    model_id: str
    content: str
    elapsed_sec: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    neurons: float = 0.0
    error: str = ""


@runtime_checkable
class ModelAdapter(Protocol):
    """Minimal provider interface required by DAGCascadeExecutor."""

    def complete(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ModelResponse:
        ...
