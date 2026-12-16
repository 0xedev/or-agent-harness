"""Slack-budgeted CPM cascade router for cost- and SLA-constrained multi-agent DAGs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from .dag import CPMSchedule, compute_cpm_schedule
from .models import ModelSpec, TaskNode, WorkflowDAG

# Realistic 2026 multi-tier LLM catalog (USD per 1k tokens, latency in seconds)
DEFAULT_MODEL_CATALOG: List[ModelSpec] = [
    ModelSpec(
        name="economy-flash",
        tier=0,
        cost_per_1k_input=0.00015,
        cost_per_1k_output=0.00060,
        base_latency_sec=1.6,
        latency_std_sec=0.35,
        base_reliability=0.84,
    ),
    ModelSpec(
        name="balanced-sonnet",
        tier=1,
        cost_per_1k_input=0.0030,
        cost_per_1k_output=0.0150,
        base_latency_sec=2.3,
        latency_std_sec=0.45,
        base_reliability=0.93,
    ),
    ModelSpec(
        name="frontier-reasoning",
        tier=2,
        cost_per_1k_input=0.0100,
        cost_per_1k_output=0.0300,
        base_latency_sec=3.6,
        latency_std_sec=0.70,
        base_reliability=0.985,
    ),
]


@dataclass(frozen=True)
class RoutingDecision:
    """Assigned starting cascade tiers and resulting expected CPM schedule."""

    assignments: Dict[str, ModelSpec]
    schedule: CPMSchedule
    expected_cost_usd: float
    expected_reliability: float


class SlackAwareRouter:
    """
    CPM Slack-Budgeted Cascade Router.

    Core Operations Research insight:
      1. Every node begins at its lowest feasible starting tier (typically Tier 0) so
         it benefits from cheap economy tokens AND multi-tier cascade recovery
         (T0 -> T1 -> T2) on failure.
      2. Expected node duration E[T_i | start_tier] explicitly models expected cascade
         latency: E[T_i] = L(m_k) + (1 - p_k) * L(m_{k+1}) + (1 - p_k)(1 - p_{k+1}) * L(m_{k+2}).
         Skipping Tier 0 (starting directly at Tier 1 or Tier 2) *crashes* expected
         node duration when Tier 0's failure probability is high, at an incremental
         expected dollar cost Delta_C.
      3. On positive-slack branches (S_i > 0), cascading from Tier 0 happens *inside*
         the free float window with zero makespan penalty.
      4. The router ONLY crashes critical-path nodes (S_i == 0) in order of maximum
         makespan reduction per dollar (Delta_Makespan / Delta_Cost) until the SLA
         ceiling (dag.sla_latency_sec) is satisfied or the budget (dag.cost_budget_usd)
         is reached.
    """

    def __init__(
        self,
        catalog: Sequence[ModelSpec] = DEFAULT_MODEL_CATALOG,
        reliability_target: float = 0.90,
        critical_path_weight: float = 1.6,
    ) -> None:
        self.catalog = sorted(catalog, key=lambda m: m.tier)
        self.reliability_target = reliability_target
        self.critical_path_weight = critical_path_weight

    def _model_by_tier(self, tier: int) -> ModelSpec:
        for m in self.catalog:
            if m.tier == tier:
                return m
        return self.catalog[-1]

    def expected_cascade_duration(self, node: TaskNode, start_tier: int) -> float:
        """Expected wall-clock duration when cascading upward from `start_tier` on failure."""
        total_lat = 0.0
        prob_reach = 1.0
        for m in self.catalog:
            if m.tier < start_tier:
                continue
            total_lat += prob_reach * m.base_latency_sec
            p = m.success_probability(node.difficulty)
            prob_reach *= (1.0 - p)
        return total_lat

    def expected_cascade_cost(self, node: TaskNode, start_tier: int) -> float:
        """Expected LLM dollar cost when cascading upward from `start_tier` on failure."""
        total_cost = 0.0
        prob_reach = 1.0
        for m in self.catalog:
            if m.tier < start_tier:
                continue
            total_cost += prob_reach * m.expected_cost(node.input_tokens, node.output_tokens)
            p = m.success_probability(node.difficulty)
            prob_reach *= (1.0 - p)
        return total_cost

    def expected_cascade_reliability(self, node: TaskNode, start_tier: int) -> float:
        """Probability that at least one tier in [start_tier .. max_tier] succeeds."""
        prob_all_fail = 1.0
        for m in self.catalog:
            if m.tier < start_tier:
                continue
            prob_all_fail *= (1.0 - m.success_probability(node.difficulty))
        return 1.0 - prob_all_fail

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

    def _workflow_reliability(
        self, dag: WorkflowDAG, assignments: Dict[str, ModelSpec]
    ) -> float:
        prob = 1.0
        for nid, node in dag.nodes.items():
            prob *= self.expected_cascade_reliability(node, assignments[nid].tier)
        return prob

    def route(self, dag: WorkflowDAG) -> RoutingDecision:
        """Compute CPM slack-budgeted starting cascade tiers."""
        # Step 1: Start non-transactional nodes at minimum feasible tier (Tier 0) to exploit
        # cheap tokens and cascade recovery inside slack windows; enforce a Tier >= 1 safety
        # floor on irreversible side-effect nodes to bound silent semantic error risk.
        assignments: Dict[str, ModelSpec] = {
            nid: self._model_by_tier(max(node.min_tier, 1) if node.has_side_effect else node.min_tier)
            for nid, node in dag.nodes.items()
        }
        max_tier = self.catalog[-1].tier

        # Step 2: Classical CPM Project Crashing — ONLY crash zero-slack critical-path nodes
        # while expected makespan exceeds SLA (or strictly reduces expected cost+latency).
        while True:
            durations = self._estimate_durations(dag, assignments)
            schedule = compute_cpm_schedule(dag, durations)
            curr_cost = self._total_expected_cost(dag, assignments)

            # Stop crashing as soon as expected makespan clears the SLA target!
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

                # Evaluate jumping to any higher tier (T0->T1 or T0->T2) on this critical node
                for cand_tier in range(curr_model.tier + 1, max_tier + 1):
                    cand_model = self._model_by_tier(cand_tier)
                    cand_assignments = dict(assignments)
                    cand_assignments[nid] = cand_model

                    cand_cost = self._total_expected_cost(dag, cand_assignments)
                    if cand_cost > dag.cost_budget_usd:
                        continue

                    cand_durations = self._estimate_durations(dag, cand_assignments)
                    cand_schedule = compute_cpm_schedule(dag, cand_durations)
                    makespan_saved = schedule.makespan - cand_schedule.makespan
                    if makespan_saved <= 1e-4:
                        continue

                    delta_cost = max(1e-6, cand_cost - curr_cost)
                    # Classic CPM crashing criterion: max time saved per marginal dollar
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
        final_cost = self._total_expected_cost(dag, assignments)
        final_rel = self._workflow_reliability(dag, assignments)

        return RoutingDecision(
            assignments=assignments,
            schedule=final_schedule,
            expected_cost_usd=final_cost,
            expected_reliability=final_rel,
        )
