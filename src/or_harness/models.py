"""Core domain models for the OR-guided agent orchestration harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class ModelSpec:
    """Cost, latency, and capability profile of an LLM tier."""

    name: str
    tier: int  # 0 = economy/fast-cheap, 1 = mid-tier, 2 = frontier reasoning
    cost_per_1k_input: float  # USD per 1,000 input tokens
    cost_per_1k_output: float  # USD per 1,000 output tokens
    base_latency_sec: float  # Mean wall-clock latency for a standard step
    latency_std_sec: float  # Standard deviation of wall-clock latency
    base_reliability: float  # Base probability of valid tool/schema execution on difficulty=0.5

    def expected_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1000.0) * self.cost_per_1k_input + (
            output_tokens / 1000.0
        ) * self.cost_per_1k_output

    def success_probability(self, difficulty: float) -> float:
        """Logistic-style adjustment of execution reliability for task difficulty in [0, 1]."""
        # Higher-tier models degrade much more slowly on hard tasks.
        slope = {0: 0.42, 1: 0.24, 2: 0.11}.get(self.tier, 0.25)
        prob = self.base_reliability - slope * (difficulty - 0.5)
        return max(0.35, min(0.995, prob))


@dataclass(frozen=True)
class TaskNode:
    """A single agentic subtask inside a workflow DAG."""

    node_id: str
    name: str
    dependencies: Sequence[str] = field(default_factory=tuple)
    difficulty: float = 0.5  # [0.0, 1.0]; higher = harder reasoning/tool use
    input_tokens: int = 1200
    output_tokens: int = 350
    has_side_effect: bool = False  # True for transactional writes (orders, payouts, bans)
    min_tier: int = 0  # Minimum allowed model tier
    required_fields: Sequence[str] = field(default_factory=tuple)


@dataclass
class WorkflowDAG:
    """Directed Acyclic Graph representing a multi-step agentic workflow."""

    workflow_id: str
    nodes: Dict[str, TaskNode]
    sla_latency_sec: float = 12.0
    cost_budget_usd: float = 0.08

    @classmethod
    def from_nodes(
        cls,
        workflow_id: str,
        nodes: Sequence[TaskNode],
        sla_latency_sec: float = 12.0,
        cost_budget_usd: float = 0.08,
    ) -> "WorkflowDAG":
        node_map = {n.node_id: n for n in nodes}
        for n in nodes:
            for dep in n.dependencies:
                if dep not in node_map:
                    raise ValueError(
                        f"Node '{n.node_id}' depends on unknown node '{dep}'"
                    )
        return cls(
            workflow_id=workflow_id,
            nodes=node_map,
            sla_latency_sec=sla_latency_sec,
            cost_budget_usd=cost_budget_usd,
        )


@dataclass
class StepOutcome:
    """Execution trace of a single subtask."""

    node_id: str
    model_used: str
    attempts: int
    succeeded: bool
    escalated_to_human: bool
    wall_latency_sec: float
    cost_usd: float
    duplicate_side_effects_prevented: int = 0
    corrupted_side_effect: bool = False
    envelope_hash: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowMetrics:
    """Aggregate metrics for a completed workflow run."""

    workflow_id: str
    strategy: str
    succeeded: bool
    total_wall_latency_sec: float
    total_cost_usd: float
    sla_violated: bool
    budget_violated: bool
    human_handoffs: int
    total_retries: int
    duplicate_side_effects_prevented: int
    corrupted_side_effects: int
    critical_path_nodes: List[str] = field(default_factory=list)
    step_outcomes: List[StepOutcome] = field(default_factory=list)
