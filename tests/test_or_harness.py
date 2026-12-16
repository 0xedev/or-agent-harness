"""Unit tests for the OR-ACP core library and non-oracle verifiers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from or_harness import (
    DEFAULT_MODEL_CATALOG,
    DeterministicExecutionGuard,
    DeterministicRuleVerifier,
    EnvelopeValidationError,
    EscalationAction,
    HumanOperatorQueue,
    IntentEnvelope,
    LLMJudgeVerifier,
    MDPEscalationPolicy,
    ModelSpec,
    SelfConfidenceVerifier,
    SlackAwareRouter,
    TaskNode,
    VerifierType,
    WorkflowDAG,
    compute_cpm_schedule,
    compute_verifier_confusion,
    expected_calibration_error,
    load_catalog_from_eval,
    overconfidence_rate,
    wilson_ci,
)


class TestCPMScheduler(unittest.TestCase):
    def test_critical_path_and_slack(self) -> None:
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
        cf_catalog = [
            ModelSpec("cf-3b", 0, 0.00018, 0.0, 1.87, 0.35, 0.62),
            ModelSpec("cf-17b", 1, 0.00064, 0.0, 3.01, 0.55, 0.80),
            ModelSpec("cf-70b", 2, 0.00114, 0.0, 2.72, 0.50, 0.88),
        ]
        dag = WorkflowDAG.from_nodes(
            "test_route",
            [
                TaskNode("n1", "Parse", difficulty=0.25, input_tokens=1000, output_tokens=0),
                TaskNode("n2", "Hard Critical A", dependencies=("n1",), difficulty=0.90, input_tokens=1000, output_tokens=0),
                TaskNode("n3", "Parallel Slack", dependencies=("n1",), difficulty=0.85, input_tokens=1000, output_tokens=0),
                TaskNode("n4", "Hard Critical B", dependencies=("n2",), difficulty=0.90, input_tokens=1000, output_tokens=0),
                TaskNode("n5", "Join", dependencies=("n3", "n4"), difficulty=0.25, input_tokens=1000, output_tokens=0),
            ],
            sla_latency_sec=9.5,
            cost_budget_usd=0.05,
        )
        router = SlackAwareRouter(cf_catalog)
        dec = router.route(dag)
        self.assertLessEqual(dec.expected_cost_usd, dag.cost_budget_usd + 1e-6)
        self.assertEqual(dec.assignments["n3"].tier, 0)
        self.assertGreaterEqual(max(dec.assignments["n2"].tier, dec.assignments["n4"].tier), 1)

    def test_imperfect_verifier_skips_tier0_without_difficulty_oracle(self) -> None:
        # Even with uniform unknown difficulty (use_difficulty_prior=False),
        # a noisy verifier (FNR=0.40) automatically routes directly to a stronger tier
        # while a deterministic verifier (FNR=0.0) stays at Tier 0 (FrugalGPT behavior).
        dag = WorkflowDAG.from_nodes(
            "test_fnr",
            [
                TaskNode(
                    "det_step",
                    "Deterministic Schema Step",
                    verifier_type=VerifierType.DETERMINISTIC,
                    verifier_fnr=0.0,
                    error_penalty_usd=5.0,
                ),
                TaskNode(
                    "noisy_step",
                    "Noisy Semantic Step",
                    dependencies=("det_step",),
                    verifier_type=VerifierType.SELF_CONFIDENCE,
                    verifier_fnr=0.40,
                    error_penalty_usd=5.0,
                ),
            ],
            sla_latency_sec=30.0,
            cost_budget_usd=0.10,
        )
        router = SlackAwareRouter(DEFAULT_MODEL_CATALOG, use_difficulty_prior=False)
        dec = router.route(dag)
        self.assertEqual(dec.assignments["det_step"].tier, 0)
        self.assertGreaterEqual(dec.assignments["noisy_step"].tier, 1)

    def test_load_catalog_from_empirical_eval(self) -> None:
        eval_file = ROOT / "experiments" / "results" / "live_cloudflare_eval_v3.json"
        if eval_file.exists():
            cat = load_catalog_from_eval(eval_file)
            self.assertEqual(len(cat), 3)
            self.assertEqual([m.tier for m in cat], [0, 1, 2])
            self.assertGreater(cat[0].base_latency_sec, 0.0)


class TestNonOracleVerifiers(unittest.TestCase):
    def test_self_confidence_and_calibration_metrics(self) -> None:
        v = SelfConfidenceVerifier(threshold=0.80, required_fields=("intent", "confidence"))
        res_hi = v.verify('{"intent": "buy", "confidence": 0.92}')
        res_lo = v.verify('{"intent": "buy", "confidence": 0.60}')
        self.assertTrue(res_hi.passed)
        self.assertFalse(res_lo.passed)

        # Overconfidence: 2 wrong predictions, 1 claimed 0.90 -> 50% overconfidence rate
        oc = overconfidence_rate([0.90, 0.50, 0.95], [False, False, True], threshold=0.80)
        self.assertAlmostEqual(oc, 0.5)
        ece = expected_calibration_error([0.9, 0.9], [True, False], n_bins=5)
        self.assertAlmostEqual(ece, 0.4, places=5)
        lo, hi = wilson_ci(80, 100)
        self.assertLess(lo, 0.80)
        self.assertGreater(hi, 0.80)

    def test_deterministic_rule_and_llm_judge_verifiers(self) -> None:
        det = DeterministicRuleVerifier(
            required_fields=("qty", "unit_price", "total"),
            rule_fn=lambda d: (d["qty"] * d["unit_price"] == d["total"], "math_mismatch"),
        )
        self.assertTrue(det.verify('{"qty": 2, "unit_price": 500, "total": 1000}').passed)
        self.assertFalse(det.verify('{"qty": 2, "unit_price": 500, "total": 999}').passed)

        judge = LLMJudgeVerifier(
            judge_fn=lambda _p: ('{"verdict": "fail", "score": 0.2, "reason": "wrong intent"}', 0.5, 0.001),
            required_fields=("intent",),
        )
        res = judge.verify("Buy rice", '{"intent": "cancel_order"}')
        self.assertFalse(res.passed)
        self.assertAlmostEqual(res.latency_sec, 0.5)

        conf = compute_verifier_confusion([True, False, True, False], [True, False, False, True])
        self.assertAlmostEqual(conf["fnr"], 0.5)
        self.assertAlmostEqual(conf["fpr"], 0.5)


class TestMDPEscalation(unittest.TestCase):
    def test_exact_queue_backlog_never_exceeds_total_enqueued(self) -> None:
        hq = HumanOperatorQueue(num_operators=4, mean_service_time_sec=45.0)
        for _ in range(10):
            hq.enqueue(now_sec=0.0, service_time_sec=180.0)
        self.assertEqual(hq.current_backlog(0.0), 10)
        self.assertEqual(hq.peak_backlog, 10)
        self.assertLessEqual(hq.peak_backlog, hq.total_escalations)
        self.assertEqual(hq.current_waiting(0.0), 6)

    def test_idle_vs_congested_dynamic_regime_switching(self) -> None:
        node = TaskNode(
            "n_risky",
            "High-Stakes Side Effect",
            difficulty=0.80,
            has_side_effect=True,
            verifier_type=VerifierType.SELF_CONFIDENCE,
            verifier_fnr=0.40,
        )
        policy = MDPEscalationPolicy(
            DEFAULT_MODEL_CATALOG,
            max_ai_attempts=3,
            latency_penalty_per_sec=0.004,
            side_effect_risk_penalty_usd=10.00,
        )

        idle_hq = HumanOperatorQueue(num_operators=2, mean_service_time_sec=45.0)
        w_star = policy.switching_threshold_sec(node, DEFAULT_MODEL_CATALOG[1], idle_hq)
        self.assertGreater(w_star, 45.0)

        dec_idle = policy.decide(
            node=node,
            current_model=DEFAULT_MODEL_CATALOG[0],
            attempt_num=1,
            now_sec=10.0,
            human_queue=idle_hq,
            remaining_budget_usd=0.10,
        )
        self.assertEqual(dec_idle.action, EscalationAction.HUMAN_HANDOFF)

        busy_hq = HumanOperatorQueue(num_operators=1, mean_service_time_sec=45.0)
        tickets_needed = int(w_star // 45.0) + 2
        for _ in range(tickets_needed):
            busy_hq.enqueue(now_sec=10.0, service_time_sec=45.0)
        self.assertGreater(busy_hq.estimated_wait_sec(10.0), w_star)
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
