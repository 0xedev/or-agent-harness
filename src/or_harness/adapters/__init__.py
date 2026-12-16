"""Model provider adapters for live execution (Cloudflare Workers AI, LiteLLM)."""

from .base import ModelAdapter, ModelResponse
from .cloudflare import CloudflareWorkersAIAdapter
from .litellm_adapter import LiteLLMAdapter
from .openai_compat import OpenAICompatibleAdapter

__all__ = [
    "ModelAdapter",
    "ModelResponse",
    "CloudflareWorkersAIAdapter",
    "LiteLLMAdapter",
    "OpenAICompatibleAdapter",
]
