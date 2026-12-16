"""Unit tests for v4 OnlineReliabilityTracker and OpenAICompatibleAdapter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from or_harness import (
    DEFAULT_MODEL_CATALOG,
    OnlineReliabilityTracker,
    SlackAwareRouter,
    TaskNode,
    VerifierType,
    WorkflowDAG,
)
from or_harness.adapters import OpenAICompatibleAdapter


class TestOnlineCalibration(unittest.TestCase):
    def test_online_tracker_learns_small_model_overconfidence_and_triggers_skip(self) -> None:
        tracker = OnlineReliabilityTracker(tiers=(0, 1, 2), decay=0.98)

        # Simulate 25 audited Tier-0 semantic calls where 3B is 45% accurate and 95% overconfident
        for i in range(25):
            ok = i < 11
            # Every wrong answer still accepted by SelfConfidenceVerifier
            accepted = True if not ok else True
            tracker.observe_step(0, VerifierType.SELF_CONFIDENCE, ok, accepted)

        # Simulate 25 audited Tier-2 calls where frontier is 92% accurate
        for i in range(25):
            tracker.observe_step(2, VerifierType.SELF_CONFIDENCE, i < 23, True)

        # Deterministic verifier catches every wrong math answer (FNR -> near 0)
        for _ in range(15):
            tracker.observe_step(0, VerifierType.DETERMINISTIC, False, False)

        self.assertGreater(tracker.estimated_fnr(VerifierType.SELF_CONFIDENCE), 0.80)
        self.assertLess(tracker.estimated_fnr(VerifierType.DETERMINISTIC), 0.15)
        self.assertGreater(tracker.estimated_accuracy(2), tracker.estimated_accuracy(0) + 0.30)

        # Verify SlackAwareRouter uses online-calibrated catalog to skip T0 on semantic step
        # while keeping deterministic SQL step on T0!
        cal_cat = tracker.calibrated_catalog(DEFAULT_MODEL_CATALOG)
        dag = WorkflowDAG.from_nodes(
            "online_route_test",
            [
                TaskNode(
                    "n_sem",
                    "Semantic Step",
                    verifier_type=VerifierType.SELF_CONFIDENCE,
                    verifier_fnr=tracker.estimated_fnr(VerifierType.SELF_CONFIDENCE),
                    error_penalty_usd=5.0,
                ),
                TaskNode(
                    "n_sql",
                    "SQL Step",
                    dependencies=("n_sem",),
                    verifier_type=VerifierType.DETERMINISTIC,
                    verifier_fnr=0.0,
                    error_penalty_usd=5.0,
                ),
            ],
            sla_latency_sec=20.0,
            cost_budget_usd=0.05,
        )
        dec = SlackAwareRouter(cal_cat, use_difficulty_prior=False).route(dag)
        self.assertEqual(dec.assignments["n_sem"].tier, 2)
        self.assertEqual(dec.assignments["n_sql"].tier, 0)

    def test_online_tracker_adapts_to_midstream_drift(self) -> None:
        # Decay=0.90 adapts quickly when model quality drops suddenly mid-stream
        tracker = OnlineReliabilityTracker(tiers=(0,), decay=0.90)
        for _ in range(25):
            tracker.observe_step(0, VerifierType.SELF_CONFIDENCE, True, True)
        acc_before = tracker.estimated_accuracy(0)
        self.assertGreater(acc_before, 0.85)

        # Sudden drift: 25 consecutive failures (all accepted silently)
        for _ in range(25):
            tracker.observe_step(0, VerifierType.SELF_CONFIDENCE, False, True)
        acc_after = tracker.estimated_accuracy(0)
        self.assertLess(acc_after, 0.20)
        self.assertGreater(tracker.estimated_fnr(VerifierType.SELF_CONFIDENCE), 0.85)

    def test_openai_compat_cost_estimation(self) -> None:
        adapter = OpenAICompatibleAdapter(
            base_url="https://api.groq.com/openai/v1",
            api_key="dummy",
            cost_per_1m_in_by_model={"openai/gpt-oss-120b": 0.15},
            cost_per_1m_out_by_model={"openai/gpt-oss-120b": 0.60},
        )
        cost = adapter._estimate_cost("openai/gpt-oss-120b", 1000, 500)
        self.assertAlmostEqual(cost, 0.00015 + 0.00030, places=8)

    def test_observe_trace_step_prevents_survivorship_bias_and_prunes_dominated_tier(self) -> None:
        from or_harness import ModelSpec

        tracker = OnlineReliabilityTracker(tiers=(0, 1, 2), decay=0.98)
        # Simulate 10 cascades where T0 fails, T1 fails, and T2 succeeds (no survivorship bias!)
        for _ in range(10):
            tracker.observe_trace_step(
                tiers_tried=[0, 1, 2],
                verifier_type=VerifierType.DETERMINISTIC,
                verifier_passed=True,
                audited=True,
                ground_truth_correct=True,
                upstream_ok=True,
            )
        # Also simulate an upstream-poisoned step that must NOT blame T2
        for _ in range(10):
            tracker.observe_trace_step(
                tiers_tried=[2],
                verifier_type=VerifierType.SELF_CONFIDENCE,
                verifier_passed=True,
                audited=True,
                ground_truth_correct=False,
                upstream_ok=False,
            )
        # T0 and T1 must have low learned accuracy (failures recorded!), T2 stays high
        self.assertLess(tracker.estimated_accuracy(0), 0.25)
        self.assertLess(tracker.estimated_accuracy(1), 0.25)
        self.assertGreater(tracker.estimated_accuracy(2), 0.85)

        # Pareto pruning must automatically drop costlier, weaker dense T1 while keeping cheap T0 & strong T2
        inverted_catalog = [
            ModelSpec("cheap-t0", 0, 0.00005, 0.00020, 1.0, 0.2, 0.60),
            ModelSpec("costly-dense-t1", 1, 0.00066, 0.00100, 2.5, 0.4, 0.70),
            ModelSpec("fast-moe-t2", 2, 0.00028, 0.00042, 2.0, 0.3, 0.95),
        ]
        pruned = tracker.pareto_pruned_catalog(inverted_catalog, min_obs=4)
        pruned_tiers = [m.tier for m in pruned]
        self.assertEqual(pruned_tiers, [0, 2])


if __name__ == "__main__":
    unittest.main()
