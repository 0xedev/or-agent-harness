"""Queue-aware failure escalation and discrete-event c-server FIFO operator queue."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from .models import ModelSpec, TaskNode


class EscalationAction(str, Enum):
    RETRY_SAME = "retry_same"
    ESCALATE_MODEL = "escalate_model"
    HUMAN_HANDOFF = "human_handoff"


@dataclass(frozen=True)
class EscalationDecision:
    action: EscalationAction
    target_model: ModelSpec
    expected_total_cost: float
    estimated_human_wait_sec: float
    reason: str


class HumanOperatorQueue:
    """
    Discrete-event c-server FIFO operator queue tracking live human support backlog.

    Tracks each operator's next-free timestamp and exact (arrival, start, finish)
    intervals for every ticket so `current_backlog(now_sec)` reports the exact
    count of tickets currently waiting or in service (strictly <= total_escalations).
    """

    def __init__(
        self,
        num_operators: int = 3,
        mean_service_time_sec: float = 45.0,
        human_hourly_cost_usd: float = 18.0,
        human_reliability: float = 0.98,
    ) -> None:
        self.num_operators = max(1, num_operators)
        self.mean_service_time_sec = mean_service_time_sec
        self.human_hourly_cost_usd = human_hourly_cost_usd
        self.human_reliability = human_reliability
        self._operator_free_at = [0.0 for _ in range(self.num_operators)]
        self._tickets: list[tuple[float, float, float]] = []
        self.total_escalations = 0
        self.peak_backlog = 0
        self.peak_waiting_only = 0

    def current_backlog(self, now_sec: float) -> int:
        """Exact number of tickets in system (waiting + in service) at `now_sec`."""
        return sum(1 for arr, _st, fin in self._tickets if arr <= now_sec < fin)

    def current_waiting(self, now_sec: float) -> int:
        """Exact number of tickets waiting in queue (not yet started) at `now_sec`."""
        return sum(1 for arr, st, _fin in self._tickets if arr <= now_sec < st)

    def estimated_wait_sec(self, now_sec: float) -> float:
        """Expected waiting + service time if a ticket is handed off at `now_sec`."""
        earliest_free = min(self._operator_free_at)
        queue_wait = max(0.0, earliest_free - now_sec)
        return queue_wait + self.mean_service_time_sec

    def direct_ticket_cost_usd(self) -> float:
        return (self.mean_service_time_sec / 3600.0) * self.human_hourly_cost_usd

    def enqueue(self, now_sec: float, service_time_sec: float | None = None) -> float:
        """Assign a human handoff to the earliest-available operator; return total delay."""
        svc = service_time_sec if service_time_sec is not None else self.mean_service_time_sec
        idx = min(range(self.num_operators), key=lambda i: self._operator_free_at[i])
        start = max(now_sec, self._operator_free_at[idx])
        finish = start + svc
        self._operator_free_at[idx] = finish
        self._tickets.append((now_sec, start, finish))
        self.total_escalations += 1
        in_sys = self.current_backlog(now_sec)
        waiting = self.current_waiting(now_sec)
        self.peak_backlog = max(self.peak_backlog, in_sys)
        self.peak_waiting_only = max(self.peak_waiting_only, waiting)
        return finish - now_sec


class MDPEscalationPolicy:
    """
    Queue-aware expected-cost escalation policy for caught step failures.

    After a caught failure at time `t`, compares expected generalized cost of:
      - HUMAN_HANDOFF:
          J_H(t) = c_H + lambda_lat * W_H(t) + (1 - p_H) * risk_penalty(node)
      - AI recovery u in {RETRY_SAME, ESCALATE_MODEL}:
          J(u, t) = c_u + lambda_lat * L(u) + (1 - p_u) * J_H(t) + silent_err(u) * risk_penalty(node)

    Solving J(u, t) < J_H(t) gives a simple cost-equality wait threshold W*(u):
      - When queue wait W_H(t) <= W*(u) on high-risk steps, human review is cheaper
        in expected risk-adjusted cost.
      - When operator congestion pushes W_H(t) > W*(u), the controller switches to
        stronger-tier AI escalation to protect latency and keep operator load bounded.
    """

    def __init__(
        self,
        catalog: Sequence[ModelSpec],
        max_ai_attempts: int = 3,
        latency_penalty_per_sec: float = 0.004,
        base_risk_penalty_usd: float = 0.60,
        side_effect_risk_penalty_usd: float = 6.00,
    ) -> None:
        self.catalog = sorted(catalog, key=lambda m: m.tier)
        self.max_ai_attempts = max_ai_attempts
        self.latency_penalty_per_sec = latency_penalty_per_sec
        self.base_risk_penalty_usd = base_risk_penalty_usd
        self.side_effect_risk_penalty_usd = side_effect_risk_penalty_usd

    def _next_tier_model(self, current: ModelSpec) -> ModelSpec | None:
        for m in self.catalog:
            if m.tier > current.tier:
                return m
        return None

    def _silent_error_rate(self, model: ModelSpec, node: TaskNode) -> float:
        """
        Estimated probability that an AI recovery attempt produces an undetected silent error:
            P(silent error | model, node) = (1 - p(model, node)) * verifier_fnr(node).

        When a step has a deterministic verifier (verifier_fnr == 0.0), silent error risk
        is zero, so the controller never wastes human operators before exhausting cheaper AI tiers.
        """
        fnr = max(0.0, min(1.0, node.verifier_fnr))
        return (1.0 - model.success_probability(node.difficulty)) * fnr

    def switching_threshold_sec(
        self,
        node: TaskNode,
        target_model: ModelSpec,
        human_queue: HumanOperatorQueue,
    ) -> float:
        """
        Queue wait W*(u) in seconds where escalating to `target_model` breaks even
        with `HUMAN_HANDOFF` in expected generalized cost.
        """
        risk_penalty = (
            self.side_effect_risk_penalty_usd
            if node.has_side_effect
            else self.base_risk_penalty_usd
        )
        p_u = max(1e-6, target_model.success_probability(node.difficulty))
        c_u = target_model.expected_cost(node.input_tokens, node.output_tokens)
        silent_u = self._silent_error_rate(target_model, node)
        c_h = human_queue.direct_ticket_cost_usd()
        lam = max(1e-9, self.latency_penalty_per_sec)

        lhs = (c_u + lam * target_model.base_latency_sec + silent_u * risk_penalty) / p_u
        rhs_fixed = c_h + (1.0 - human_queue.human_reliability) * risk_penalty
        return (lhs - rhs_fixed) / lam

    def decide(
        self,
        node: TaskNode,
        current_model: ModelSpec,
        attempt_num: int,
        now_sec: float,
        human_queue: HumanOperatorQueue,
        remaining_budget_usd: float,
    ) -> EscalationDecision:
        """Select minimum expected-cost recovery action given live queue state."""
        risk_penalty = (
            self.side_effect_risk_penalty_usd
            if node.has_side_effect
            else self.base_risk_penalty_usd
        )
        human_wait = human_queue.estimated_wait_sec(now_sec)
        human_cost = (
            human_queue.direct_ticket_cost_usd()
            + self.latency_penalty_per_sec * human_wait
            + (1.0 - human_queue.human_reliability) * risk_penalty
        )

        if attempt_num >= self.max_ai_attempts:
            return EscalationDecision(
                action=EscalationAction.HUMAN_HANDOFF,
                target_model=current_model,
                expected_total_cost=human_cost,
                estimated_human_wait_sec=human_wait,
                reason="max_ai_attempts_reached",
            )

        candidates: list[EscalationDecision] = [
            EscalationDecision(
                action=EscalationAction.HUMAN_HANDOFF,
                target_model=current_model,
                expected_total_cost=human_cost,
                estimated_human_wait_sec=human_wait,
                reason="queue_adjusted_human_handoff",
            )
        ]

        effective_allowance = max(remaining_budget_usd, human_queue.direct_ticket_cost_usd())

        # Option 1: Retry on same model (discounted for correlated failure)
        p_same = max(
            0.20, current_model.success_probability(node.difficulty) * (0.85 ** attempt_num)
        )
        c_same = current_model.expected_cost(node.input_tokens, node.output_tokens)
        if c_same <= effective_allowance:
            silent_same = self._silent_error_rate(current_model, node)
            j_same = (
                c_same
                + self.latency_penalty_per_sec * current_model.base_latency_sec
                + (1.0 - p_same) * human_cost
                + silent_same * risk_penalty
            )
            candidates.append(
                EscalationDecision(
                    action=EscalationAction.RETRY_SAME,
                    target_model=current_model,
                    expected_total_cost=j_same,
                    estimated_human_wait_sec=human_wait,
                    reason="retry_cheaper_than_escalation",
                )
            )

        # Option 2: Escalate to next model tier
        next_model = self._next_tier_model(current_model)
        if next_model is not None:
            c_next = next_model.expected_cost(node.input_tokens, node.output_tokens)
            if c_next <= effective_allowance:
                p_next = next_model.success_probability(node.difficulty)
                silent_next = self._silent_error_rate(next_model, node)
                j_next = (
                    c_next
                    + self.latency_penalty_per_sec * next_model.base_latency_sec
                    + (1.0 - p_next) * human_cost
                    + silent_next * risk_penalty
                )
                candidates.append(
                    EscalationDecision(
                        action=EscalationAction.ESCALATE_MODEL,
                        target_model=next_model,
                        expected_total_cost=j_next,
                        estimated_human_wait_sec=human_wait,
                        reason="model_escalation_beats_human_queue",
                    )
                )

        return min(candidates, key=lambda d: d.expected_total_cost)
