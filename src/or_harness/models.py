"""Core domain models and empirical model catalog loader for or-agent-harness."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


class VerifierType(str, Enum):
    """Kind of runtime check available for a workflow step."""

    DETERMINISTIC = "deterministic"  # Schema + arithmetic/rule/DB invariants (low FNR)
    LLM_JUDGE = "llm_judge"  # Secondary LLM critic checking semantic compliance
    SELF_CONFIDENCE = "self_confidence"  # Model's own reported confidence (high FNR on small tiers)


@dataclass(frozen=True)
class ModelSpec:
    """Measured cost, latency, and accuracy profile of an LLM tier."""

    name: str
    tier: int  # 0 = economy, 1 = mid-tier, 2 = frontier
    cost_per_1k_input: float  # USD per 1,000 input tokens
    cost_per_1k_output: float  # USD per 1,000 output tokens
    base_latency_sec: float  # Mean wall-clock latency for a single call
    latency_std_sec: float  # Standard deviation of wall-clock latency
    base_reliability: float  # Mean accuracy at neutral difficulty (0.5)
    model_id: str = ""  # Provider model identifier (e.g. Cloudflare / LiteLLM string)
    band_pass_rates: Optional[Tuple[float, float, float]] = None  # (easy, medium, hard)

    def expected_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1000.0) * self.cost_per_1k_input + (
            output_tokens / 1000.0
        ) * self.cost_per_1k_output

    def success_probability(self, difficulty: float = 0.5) -> float:
        """
        Estimated step accuracy for a task difficulty prior in [0, 1].

        When empirical (easy, medium, hard) pass rates are provided, linearly
        interpolates between easy (0.25), medium (0.55), and hard (0.85).
        When difficulty is unknown, callers pass the neutral default 0.5.
        """
        if self.band_pass_rates is not None:
            p_e, p_m, p_h = self.band_pass_rates
            if difficulty <= 0.25:
                return max(0.05, min(0.995, p_e))
            if difficulty <= 0.55:
                t = (difficulty - 0.25) / 0.30
                return max(0.05, min(0.995, p_e + t * (p_m - p_e)))
            if difficulty <= 0.85:
                t = (difficulty - 0.55) / 0.30
                return max(0.05, min(0.995, p_m + t * (p_h - p_m)))
            return max(0.05, min(0.995, p_h))

        slope = {0: 0.42, 1: 0.24, 2: 0.11}.get(self.tier, 0.25)
        prob = self.base_reliability - slope * (difficulty - 0.5)
        return max(0.05, min(0.995, prob))


# Empirical Cloudflare Workers AI catalog measured from live inference runs
# (Cloudflare Workers AI published neuron pricing: $0.011 per 1,000 Neurons;
# cost_per_1k scaled proportionally to measured neurons per token).
EMPIRICAL_CLOUDFLARE_CATALOG: List[ModelSpec] = [
    ModelSpec(
        name="cf-llama-3.2-3b",
        tier=0,
        model_id="@cf/meta/llama-3.2-3b-instruct",
        cost_per_1k_input=0.000051,
        cost_per_1k_output=0.000335,
        base_latency_sec=1.87,
        latency_std_sec=0.22,
        base_reliability=0.617,
        band_pass_rates=(1.00, 0.40, 0.45),
    ),
    ModelSpec(
        name="cf-llama-4-scout-17b",
        tier=1,
        model_id="@cf/meta/llama-4-scout-17b-16e-instruct",
        cost_per_1k_input=0.000270,
        cost_per_1k_output=0.000850,
        base_latency_sec=3.01,
        latency_std_sec=0.62,
        base_reliability=0.800,
        band_pass_rates=(1.00, 0.60, 0.80),
    ),
    ModelSpec(
        name="cf-llama-3.3-70b",
        tier=2,
        model_id="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        cost_per_1k_input=0.000293,
        cost_per_1k_output=0.002253,
        base_latency_sec=2.72,
        latency_std_sec=1.18,
        base_reliability=0.800,
        band_pass_rates=(1.00, 0.55, 0.85),
    ),
]


def load_catalog_from_eval(eval_json_path: str | Path) -> List[ModelSpec]:
    """Load an empirical ModelSpec catalog directly from a saved live eval JSON file."""
    raw = json.loads(Path(eval_json_path).read_text(encoding="utf-8"))
    summary = raw.get("summary", {})
    specs: List[ModelSpec] = []
    # Published Cloudflare Workers AI per-1M token pricing (USD / 1k tokens)
    cf_token_pricing = {
        0: (0.000051, 0.000335),
        1: (0.000270, 0.000850),
        2: (0.000293, 0.002253),
    }
    for alias, entry in summary.items():
        tier = int(entry["tier"])
        c_in, c_out = cf_token_pricing.get(tier, (0.0005, 0.0015))
        specs.append(
            ModelSpec(
                name=alias,
                tier=tier,
                model_id=str(entry.get("model_id", alias)),
                cost_per_1k_input=c_in,
                cost_per_1k_output=c_out,
                base_latency_sec=float(entry["mean_latency_sec"]),
                latency_std_sec=float(entry["std_latency_sec"]),
                base_reliability=float(entry["overall_pass_pct"]) / 100.0,
                band_pass_rates=(
                    float(entry["easy_pass_pct"]) / 100.0,
                    float(entry["medium_pass_pct"]) / 100.0,
                    float(entry["hard_pass_pct"]) / 100.0,
                ),
            )
        )
    return sorted(specs, key=lambda m: m.tier)


@dataclass(frozen=True)
class TaskNode:
    """A single agentic subtask inside a workflow DAG."""

    node_id: str
    name: str
    dependencies: Sequence[str] = field(default_factory=tuple)
    difficulty: float = 0.5  # Optional prior in [0, 1]; 0.5 = unknown/neutral
    input_tokens: int = 1200
    output_tokens: int = 350
    has_side_effect: bool = False  # True for transactional writes (orders, payouts)
    min_tier: int = 0  # Minimum allowed model tier
    required_fields: Sequence[str] = field(default_factory=tuple)
    verifier_type: VerifierType = VerifierType.DETERMINISTIC
    verifier_fnr: float = 0.0  # Probability an incorrect answer slips past this step's verifier
    error_penalty_usd: float = 2.0  # Downstream cost if a silent error commits


@dataclass
class WorkflowDAG:
    """Directed Acyclic Graph representing a multi-step agentic workflow."""

    workflow_id: str
    nodes: Dict[str, TaskNode]
    sla_latency_sec: float = 25.0
    cost_budget_usd: float = 0.08

    @classmethod
    def from_nodes(
        cls,
        workflow_id: str,
        nodes: Sequence[TaskNode],
        sla_latency_sec: float = 25.0,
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
    silent_error: bool = False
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
    silent_errors: int = 0
    critical_path_nodes: List[str] = field(default_factory=list)
    step_outcomes: List[StepOutcome] = field(default_factory=list)
