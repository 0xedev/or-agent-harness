"""Unit tests for CloudflareWorkersAIAdapter, LiteLLMAdapter, and DAGCascadeExecutor."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from or_harness import (
    DEFAULT_MODEL_CATALOG,
    DeterministicRuleVerifier,
    TaskNode,
    VerifierType,
    WorkflowDAG,
)
from or_harness.adapters import CloudflareWorkersAIAdapter, LiteLLMAdapter, ModelResponse
from or_harness.executor import DAGCascadeExecutor


class _MockCascadeAdapter:
    """Simulates a cheap Tier 0 that fails arithmetic while Tier 1 succeeds."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ModelResponse:
        self.calls.append(model_id)
        if "3b" in model_id:
            if "QUOTE" in user_prompt:
                # Wrong arithmetic caught by DeterministicRuleVerifier
                return ModelResponse(True, model_id, '{"qty": 2, "unit": 500, "total": 999}', 1.2, 100, 30, 0.0001)
            return ModelResponse(True, model_id, '{"intent": "order", "confidence": 0.95}', 1.1, 100, 30, 0.0001)
        return ModelResponse(True, model_id, '{"qty": 2, "unit": 500, "total": 1000, "intent": "order"}', 2.0, 120, 35, 0.0005)


class TestAdaptersAndExecutor(unittest.TestCase):
    def test_litellm_adapter_with_injected_completion(self) -> None:
        def fake_completion(**kwargs):
            return {
                "choices": [{"message": {"content": '{"status": "ok"}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            }

        adapter = LiteLLMAdapter(
            completion_fn=fake_completion,
            cost_fn=lambda completion_response: 0.00042,
        )
        res = adapter.complete("openai/gpt-4o-mini", "sys", "hello")
        self.assertTrue(res.ok)
        self.assertEqual(res.content, '{"status": "ok"}')
        self.assertEqual(res.prompt_tokens, 50)
        self.assertEqual(res.completion_tokens, 12)
        self.assertAlmostEqual(res.cost_usd, 0.00042)

    def test_cloudflare_payload_parsing(self) -> None:
        raw_rest = {
            "result": {
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "neurons": 2.5},
            }
        }
        parsed = CloudflareWorkersAIAdapter._parse_payload("@cf/meta/llama-3.2-3b-instruct", raw_rest, 1.45)
        self.assertTrue(parsed.ok)
        self.assertEqual(parsed.content, '{"ok": true}')
        self.assertAlmostEqual(parsed.neurons, 2.5)
        self.assertGreater(parsed.cost_usd, 0.0)

    def test_dag_cascade_executor_escalates_on_deterministic_fail_and_skips_t0_on_high_fnr(self) -> None:
        dag = WorkflowDAG.from_nodes(
            "wf_exec_test",
            [
                TaskNode(
                    "quote",
                    "Quote Math",
                    verifier_type=VerifierType.DETERMINISTIC,
                    verifier_fnr=0.0,
                    error_penalty_usd=5.0,
                ),
                TaskNode(
                    "semantic_risk",
                    "Semantic Policy",
                    dependencies=("quote",),
                    verifier_type=VerifierType.SELF_CONFIDENCE,
                    verifier_fnr=0.45,
                    error_penalty_usd=5.0,
                ),
            ],
            sla_latency_sec=20.0,
            cost_budget_usd=0.05,
        )
        adapter = _MockCascadeAdapter()
        executor = DAGCascadeExecutor(adapter, DEFAULT_MODEL_CATALOG, "Return JSON.")
        det_quote = DeterministicRuleVerifier(
            required_fields=("qty", "unit", "total"),
            rule_fn=lambda d: (d["qty"] * d["unit"] == d["total"], "bad_total"),
        )
        det_sem = DeterministicRuleVerifier(required_fields=("intent",))

        trace = executor.execute(
            dag,
            prompt_builders={
                "quote": lambda _up: "QUOTE task",
                "semantic_risk": lambda _up: "SEMANTIC task",
            },
            verifiers={
                "quote": lambda raw, _up: det_quote.verify(raw),
                "semantic_risk": lambda raw, _up: det_sem.verify(raw),
            },
        )
        # Quote started at Tier 0 (FNR=0), failed math verifier, escalated to Tier 1 and succeeded!
        self.assertEqual(trace.steps["quote"].tiers_tried, [0, 1])
        self.assertTrue(trace.steps["quote"].verifier_passed)
        # Semantic risk had FNR=0.45 -> skipped Tier 0 directly and started at Tier >= 1!
        self.assertGreaterEqual(trace.steps["semantic_risk"].start_tier, 1)
        self.assertEqual(trace.human_handoffs, 0)


if __name__ == "__main__":
    unittest.main()
