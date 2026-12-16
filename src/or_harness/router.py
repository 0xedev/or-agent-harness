"""Verification- and CPM slack-aware cascade router for multi-agent DAGs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from .dag import CPMSchedule, compute_cpm_schedule
from .models import EMPIRICAL_CLOUDFLARE_CATALOG, ModelSpec, TaskNode, WorkflowDAG

# Default catalog uses measured Cloudflare Workers AI profiles (no invented defaults).
DEFAULT_MODEL_CATALOG: List[ModelSpec] = list(EMPIRICAL_CLOUDFLARE_CATALOG)


@dataclass(frozen=True)
class RoutingDecision:
    """Assigned starting cascade tiers and expected CPM schedule."""

    assignments: Dict[str, ModelSpec]
    schedule: CPMSchedule
    expected_cost_usd: float
    expected_generalized_cost_usd: float
    expected_silent_error_prob: float
    expected_reliability: float


class SlackAwareRouter:
    """
    Verification-Aware CPM Slack-Budgeted Cascade Router.

    Unifies three routing regimes under one expected-cost + CPM crashing rule:
      1. Imperfect verification awareness (Phase 1):
         For each step u with verifier false-negative rate FNR_u and silent-error
         penalty Lambda_u, starting at tier k yields expected step cost:
             J_step(u, k) = sum_{m >= k} r_m * [c_m + Lambda_u * FNR_u * (1 - p_m)]
         where r_{m+1} = r_m * (1 - p_m) * (1 - FNR_u) is the probability a caught
         failure cascades to tier m + 1.
           - When verification is deterministic (FNR_u = 0), J_step picks Tier 0
             (recovering FrugalGPT behavior).
           - When verification is noisy (FNR_u > 0, e.g. self-reported confidence on
             code-switched text) and Lambda_u is non-trivial, J_step automatically
             skips error-prone Tier 0 and routes directly to Tier 1 or Tier 2.
      2. CPM Critical-Path Crashing for SLA (Phase 2):
         Off-critical steps (slack > 0) keep their cheap starting tier because
         cascade retries fit inside DAG slack. Only zero-slack critical-path nodes
         are promoted, in order of maximum makespan reduction per marginal cost,
         until expected makespan satisfies dag.sla_latency_sec or the budget cap
         dag.cost_budget_usd is reached.
    """

    def __init__(
        self,
        catalog: Sequence[ModelSpec] = DEFAULT_MODEL_CATALOG,
        default_error_penalty_usd: float = 2.0,
        use_difficulty_prior: bool = True,
    ) -> None:
        self.catalog = sorted(catalog, key=lambda m: m.tier)
        self.default_error_penalty_usd = default_error_penalty_usd
        self.use_difficulty_prior = use_difficulty_prior

    def _model_by_tier(self, tier: int) -> ModelSpec:
        for m in self.catalog:
            if m.tier == tier:
                return m
        return self.catalog[-1]

    def _step_accuracy(self, model: ModelSpec, node: TaskNode) -> float:
        diff = node.difficulty if self.use_difficulty_prior else 0.5
        return model.success_probability(diff)

    def _step_penalty(self, node: TaskNode) -> float:
        return (
            node.error_penalty_usd
            if node.error_penalty_usd > 0
            else self.default_error_penalty_usd
        )

    def expected_cascade_duration(self, node: TaskNode, start_tier: int) -> float:
        """Expected wall-clock latency when cascading upward on caught failures."""
        fnr = max(0.0, min(1.0, node.verifier_fnr))
        total_lat = 0.0
        prob_reach = 1.0
        for m in self.catalog:
            if m.tier < start_tier:
                continue
            total_lat += prob_reach * m.base_latency_sec
            p = self._step_accuracy(m, node)
            # Only caught failures (not silent false negatives) trigger escalation.
            prob_reach *= (1.0 - p) * (1.0 - fnr)
        return total_lat

    def expected_cascade_cost(self, node: TaskNode, start_tier: int) -> float:
        """Expected LLM dollar spend when cascading upward on caught failures."""
        fnr = max(0.0, min(1.0, node.verifier_fnr))
        total_cost = 0.0
        prob_reach = 1.0
        for m in self.catalog:
            if m.tier < start_tier:
                continue
            total_cost += prob_reach * m.expected_cost(node.input_tokens, node.output_tokens)
            p = self._step_accuracy(m, node)
            prob_reach *= (1.0 - p) * (1.0 - fnr)
        return total_cost

    def expected_silent_error_prob(self, node: TaskNode, start_tier: int) -> float:
        """Probability that an incorrect output slips past the verifier undetected."""
        fnr = max(0.0, min(1.0, node.verifier_fnr))
        if fnr <= 0.0:
            return 0.0
        silent_p = 0.0
        prob_reach = 1.0
        for m in self.catalog:
            if m.tier < start_tier:
                continue
            p = self._step_accuracy(m, node)
            silent_p += prob_reach * (1.0 - p) * fnr
            prob_reach *= (1.0 - p) * (1.0 - fnr)
        return silent_p

    def expected_generalized_step_cost(self, node: TaskNode, start_tier: int) -> float:
        """Expected LLM cost + expected silent-error penalty."""
        llm_cost = self.expected_cascade_cost(node, start_tier)
        silent_p = self.expected_silent_error_prob(node, start_tier)
        return llm_cost + self._step_penalty(node) * silent_p

    def expected_cascade_reliability(self, node: TaskNode, start_tier: int) -> float:
        """Probability the step completes cleanly (caught failures rescued by higher tiers)."""
        fnr = max(0.0, min(1.0, node.verifier_fnr))
        prob_clean = 0.0
        prob_reach = 1.0
        for m in self.catalog:
            if m.tier < start_tier:
                continue
            p = self._step_accuracy(m, node)
            prob_clean += prob_reach * p
            prob_reach *= (1.0 - p) * (1.0 - fnr)
        return prob_clean

    def _estimate_durations(
        self, dag: WorkflowDAG, assignments: Dict[str, ModelSpec]
    ) -> Dict[str, float]:
        return {
            nid: self.expected_cascade_duration(node, assignments[nid].tier)
            for nid, node in dag.nodes.items()
        }

    def _total_expected_cost(
        self, dag: WorkflowDAG, assignments: Dict[str, ModelSpec]
    ) -> float:
        return sum(
            self.expected_cascade_cost(node, assignments[nid].tier)
            for nid, node in dag.nodes.items()
        )

    def _total_generalized_cost(
        self, dag: WorkflowDAG, assignments: Dict[str, ModelSpec]
    ) -> float:
        return sum(
            self.expected_generalized_step_cost(node, assignments[nid].tier)
            for nid, node in dag.nodes.items()
        )

    def _workflow_silent_error_prob(
        self, dag: WorkflowDAG, assignments: Dict[str, ModelSpec]
    ) -> float:
        prob_no_silent = 1.0
        for nid, node in dag.nodes.items():
            prob_no_silent *= 1.0 - self.expected_silent_error_prob(
                node, assignments[nid].tier
            )
        return 1.0 - prob_no_silent

    def _workflow_reliability(
        self, dag: WorkflowDAG, assignments: Dict[str, ModelSpec]
    ) -> float:
        prob = 1.0
        for nid, node in dag.nodes.items():
            prob *= self.expected_cascade_reliability(node, assignments[nid].tier)
        return prob

    def route(self, dag: WorkflowDAG) -> RoutingDecision:
        """Compute verification- and CPM slack-aware starting cascade tiers."""
        max_tier = self.catalog[-1].tier

        # Phase 1: Pick the minimum generalized-cost starting tier per node.
        # Under deterministic verification (FNR = 0), this selects min_tier (Tier 0).
        # Under imperfect verification (FNR > 0), this automatically skips Tier 0
        # when Tier 0's silent-error risk exceeds the token cost of a stronger model.
        assignments: Dict[str, ModelSpec] = {}
        for nid, node in dag.nodes.items():
            feasible = [m for m in self.catalog if m.tier >= node.min_tier]
            if not feasible:
                feasible = [self.catalog[-1]]
            best_m = min(
                feasible,
                key=lambda m: self.expected_generalized_step_cost(node, m.tier),
            )
            assignments[nid] = best_m

        # Enforce hard workflow LLM cost budget if Phase 1 exceeded it (downgrade
        # lowest risk-impact nodes first while respecting min_tier).
        while self._total_expected_cost(dag, assignments) > dag.cost_budget_usd:
            downgrade_nid = None
            downgrade_model = None
            best_penalty_per_dollar = float("inf")
            for nid, node in dag.nodes.items():
                curr = assignments[nid]
                if curr.tier <= node.min_tier:
                    continue
                lower = self._model_by_tier(curr.tier - 1)
                saved_llm = self.expected_cascade_cost(
                    node, curr.tier
                ) - self.expected_cascade_cost(node, lower.tier)
                if saved_llm <= 1e-9:
                    continue
                added_risk = self._step_penalty(node) * (
                    self.expected_silent_error_prob(node, lower.tier)
                    - self.expected_silent_error_prob(node, curr.tier)
                )
                ratio = added_risk / saved_llm
                if ratio < best_penalty_per_dollar:
                    best_penalty_per_dollar = ratio
                    downgrade_nid = nid
                    downgrade_model = lower
            if downgrade_nid is None or downgrade_model is None:
                break
            assignments[downgrade_nid] = downgrade_model

        # Phase 2: CPM Project Crashing — ONLY upgrade zero-slack critical-path nodes
        # while expected makespan exceeds SLA, maximizing makespan saved per extra dollar.
        while True:
            durations = self._estimate_durations(dag, assignments)
            schedule = compute_cpm_schedule(dag, durations)
            curr_llm_cost = self._total_expected_cost(dag, assignments)
            curr_gen_cost = self._total_generalized_cost(dag, assignments)

            if schedule.makespan <= dag.sla_latency_sec:
                break

            best_node_id = None
            best_next_model = None
            best_ratio = 0.0

            for nid in schedule.critical_path:
                node = dag.nodes[nid]
                curr_model = assignments[nid]
                if curr_model.tier >= max_tier:
                    continue

                for cand_tier in range(curr_model.tier + 1, max_tier + 1):
                    cand_model = self._model_by_tier(cand_tier)
                    cand_assignments = dict(assignments)
                    cand_assignments[nid] = cand_model

                    cand_llm_cost = self._total_expected_cost(dag, cand_assignments)
                    if cand_llm_cost > dag.cost_budget_usd:
                        continue

                    cand_durations = self._estimate_durations(dag, cand_assignments)
                    cand_schedule = compute_cpm_schedule(dag, cand_durations)
                    makespan_saved = schedule.makespan - cand_schedule.makespan
                    if makespan_saved <= 1e-4:
                        continue

                    cand_gen_cost = self._total_generalized_cost(dag, cand_assignments)
                    delta_cost = max(1e-6, cand_gen_cost - curr_gen_cost)
                    ratio = makespan_saved / delta_cost
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_node_id = nid
                        best_next_model = cand_model

            if best_node_id is None or best_next_model is None:
                break

            assignments[best_node_id] = best_next_model

        final_durations = self._estimate_durations(dag, assignments)
        final_schedule = compute_cpm_schedule(dag, final_durations)

        return RoutingDecision(
            assignments=assignments,
            schedule=final_schedule,
            expected_cost_usd=self._total_expected_cost(dag, assignments),
            expected_generalized_cost_usd=self._total_generalized_cost(dag, assignments),
            expected_silent_error_prob=self._workflow_silent_error_prob(dag, assignments),
            expected_reliability=self._workflow_reliability(dag, assignments),
        )
