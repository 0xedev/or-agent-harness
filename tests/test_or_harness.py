"""Unit tests for the OR Agent Control Plane core modules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from or_harness import (
    DEFAULT_MODEL_CATALOG,
    DeterministicExecutionGuard,
    EnvelopeValidationError,
    EscalationAction,
    HumanOperatorQueue,
    IntentEnvelope,
    MDPEscalationPolicy,
    SlackAwareRouter,
    TaskNode,
    WorkflowDAG,
    compute_cpm_schedule,
)


class TestCPMScheduler(unittest.TestCase):
    def test_critical_path_and_slack(self) -> None:
        # Branch A: n1 (2s) -> n2 (5s) -> n4 (1s) = 8s (critical path)
        # Branch B: n1 (2s) -> n3 (2s) -> n4 (1s) = 5s (slack = 3s)
        dag = WorkflowDAG.from_nodes(
            "test_cpm",
            [
                TaskNode("n1", "Start"),
                TaskNode("n2", "Heavy Branch", dependencies=("n1",)),
                TaskNode("n3", "Light Branch", dependencies=("n1",)),
                TaskNode("n4", "Join", dependencies=("n2", "n3")),
            ],
        )
        sched = compute_cpm_schedule(dag, {"n1": 2.0, "n2": 5.0, "n3": 2.0, "n4": 1.0})
        self.assertAlmostEqual(sched.makespan, 8.0)
        self.assertEqual(sched.critical_path, ["n1", "n2", "n4"])
        self.assertAlmostEqual(sched.node_schedules["n3"].total_slack, 3.0)
        self.assertFalse(sched.node_schedules["n3"].is_critical)
        self.assertTrue(sched.node_schedules["n2"].is_critical)

    def test_cycle_detection(self) -> None:
        dag = WorkflowDAG(
            workflow_id="cyclic",
            nodes={
                "a": TaskNode("a", "A", dependencies=("b",)),
                "b": TaskNode("b", "B", dependencies=("a",)),
            },
        )
        with self.assertRaises(ValueError):
            compute_cpm_schedule(dag, {"a": 1.0, "b": 1.0})


class TestSlackAwareRouter(unittest.TestCase):
    def test_respects_budget_and_prioritizes_critical_nodes(self) -> None:
        # Use empirical Cloudflare-like tiers where Tier 2 (2.72s, high rel) beats cascading
        # from Tier 0 (1.87s, low rel on hard tasks -> ~3.8s expected cascade) on wall-clock time.
        from or_harness import ModelSpec

        cf_catalog = [
            ModelSpec("cf-3b", 0, 0.00018, 0.0, 1.87, 0.35, 0.62),
            ModelSpec("cf-17b", 1, 0.00064, 0.0, 3.01, 0.55, 0.80),
            ModelSpec("cf-70b", 2, 0.00114, 0.0, 2.72, 0.50, 0.88),
        ]
        # Critical path: n1 -> n2 -> n4; slack branch: n3 runs in parallel with n2 + n4
        dag = WorkflowDAG.from_nodes(
            "test_route",
            [
                TaskNode("n1", "Parse", difficulty=0.25, input_tokens=1000, output_tokens=0),
                TaskNode("n2", "Hard Critical A", dependencies=("n1",), difficulty=0.90, input_tokens=1000, output_tokens=0),
                TaskNode("n3", "Parallel Slack", dependencies=("n1",), difficulty=0.85, input_tokens=1000, output_tokens=0),
                TaskNode("n4", "Hard Critical B", dependencies=("n2",), difficulty=0.90, input_tokens=1000, output_tokens=0, has_side_effect=True),
                TaskNode("n5", "Join", dependencies=("n3", "n4"), difficulty=0.25, input_tokens=1000, output_tokens=0),
            ],
            sla_latency_sec=9.5,
            cost_budget_usd=0.05,
        )
        router = SlackAwareRouter(cf_catalog)
        dec = router.route(dag)
        self.assertLessEqual(dec.expected_cost_usd, dag.cost_budget_usd + 1e-6)
        # Non-critical slack node stays on Tier 0 while critical-path bottlenecks crash upward
        self.assertEqual(dec.assignments["n3"].tier, 0)
        self.assertGreaterEqual(max(dec.assignments["n2"].tier, dec.assignments["n4"].tier), 1)


class TestMDPEscalation(unittest.TestCase):
    def test_exact_queue_backlog_never_exceeds_total_enqueued(self) -> None:
        hq = HumanOperatorQueue(num_operators=4, mean_service_time_sec=45.0)
        # Even with 10 very long 180s tickets, exact count in system must be exactly 10
        for _ in range(10):
            hq.enqueue(now_sec=0.0, service_time_sec=180.0)
        self.assertEqual(hq.current_backlog(0.0), 10)
        self.assertEqual(hq.peak_backlog, 10)
        self.assertLessEqual(hq.peak_backlog, hq.total_escalations)
        # 4 operators busy immediately, 6 tickets waiting
        self.assertEqual(hq.current_waiting(0.0), 6)

    def test_idle_vs_congested_dynamic_regime_switching(self) -> None:
        node = TaskNode("n_risky", "High-Stakes Side Effect", difficulty=0.80, has_side_effect=True)
        policy = MDPEscalationPolicy(
            DEFAULT_MODEL_CATALOG,
            max_ai_attempts=3,
            latency_penalty_per_sec=0.004,
            side_effect_risk_penalty_usd=6.00,
        )

        # Regime A: Idle human queue -> prefers safe human verification over risky Tier-1 retry
        idle_hq = HumanOperatorQueue(num_operators=2, mean_service_time_sec=45.0)
        dec_idle = policy.decide(
            node=node,
            current_model=DEFAULT_MODEL_CATALOG[0],
            attempt_num=1,
            now_sec=10.0,
            human_queue=idle_hq,
            remaining_budget_usd=0.10,
        )
        self.assertEqual(dec_idle.action, EscalationAction.HUMAN_HANDOFF)

        # Regime B: Congested human queue -> exact same node dynamically switches to AI tier escalation
        busy_hq = HumanOperatorQueue(num_operators=1, mean_service_time_sec=45.0)
        for _ in range(5):
            busy_hq.enqueue(now_sec=10.0, service_time_sec=45.0)
        dec_busy = policy.decide(
            node=node,
            current_model=DEFAULT_MODEL_CATALOG[0],
            attempt_num=1,
            now_sec=10.0,
            human_queue=busy_hq,
            remaining_budget_usd=0.10,
        )
        self.assertEqual(dec_busy.action, EscalationAction.ESCALATE_MODEL)
        self.assertEqual(dec_busy.target_model.tier, 1)


class TestDeterministicEnvelope(unittest.TestCase):
    def test_schema_and_policy_bounds_validation(self) -> None:
        with self.assertRaises(EnvelopeValidationError):
            IntentEnvelope.create(
                "wf1", "n6", "commit", {"order_id": "1"}, required_fields=("order_id", "amount")
            )
        with self.assertRaises(EnvelopeValidationError):
            IntentEnvelope.create(
                "wf1",
                "n6",
                "commit",
                {"order_id": "1", "amount": -50.0},
                required_fields=("order_id", "amount"),
                max_monetary_amount=1000.0,
            )

    def test_idempotent_outbox_blocks_duplicate_commit(self) -> None:
        guard = DeterministicExecutionGuard()
        env = IntentEnvelope.create(
            "wf1",
            "n6",
            "commit",
            {"order_id": "ord_1", "amount": 25.0},
            required_fields=("order_id", "amount"),
            max_monetary_amount=1000.0,
        )
        first_exec, rec1 = guard.commit_side_effect(env)
        second_exec, rec2 = guard.commit_side_effect(env)
        self.assertTrue(first_exec)
        self.assertFalse(second_exec)
        self.assertEqual(rec1.envelope_hash, rec2.envelope_hash)
        self.assertEqual(guard.total_blocked_duplicates, 1)


if __name__ == "__main__":
    unittest.main()
