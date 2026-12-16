"""End-to-end live DAG cascade executor connecting Router, Verifiers, and ModelAdapters."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .adapters.base import ModelAdapter, ModelResponse
from .dag import compute_cpm_schedule
from .models import ModelSpec, WorkflowDAG
from .router import SlackAwareRouter
from .verifiers import VerificationResult


@dataclass
class LiveStepTrace:
    """Execution record for a single live DAG node."""

    node_id: str
    start_tier: int
    final_tier: int
    tiers_tried: List[int]
    verifier_passed: bool
    verifier_reason: str
    wall_latency_sec: float
    total_cost_usd: float
    total_neurons: float
    raw_output: str
    parsed_payload: Optional[Dict[str, Any]] = None
    escalated_to_human: bool = False


@dataclass
class LiveWorkflowTrace:
    """Aggregate execution trace for a live multi-step DAG run."""

    workflow_id: str
    strategy: str
    wall_latency_sec: float
    total_cost_usd: float
    total_neurons: float
    sla_violated: bool
    human_handoffs: int
    steps: Dict[str, LiveStepTrace] = field(default_factory=dict)


PromptBuilder = Callable[[Dict[str, Optional[Dict[str, Any]]]], str]
StepVerifier = Callable[[str, Dict[str, Optional[Dict[str, Any]]]], VerificationResult]


class DAGCascadeExecutor:
    """
    Runs a multi-step WorkflowDAG live against any ModelAdapter (Cloudflare, LiteLLM).

    Executes independent nodes within each topological level in parallel (or
    sequentially if `max_workers=1` for rate-limited providers), applies a real
    non-oracle verifier after each LLM call, and cascades upward along `catalog`
    when verification fails.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        catalog: Sequence[ModelSpec],
        system_prompt: str,
        max_workers: int = 1,
        inter_call_sleep_sec: float = 0.0,
    ) -> None:
        self.adapter = adapter
        self.catalog = sorted(catalog, key=lambda m: m.tier)
        self.system_prompt = system_prompt
        self.max_workers = max(1, max_workers)
        self.inter_call_sleep_sec = max(0.0, inter_call_sleep_sec)

    def _run_node(
        self,
        node_id: str,
        start_tier: int,
        prompt_builder: PromptBuilder,
        verifier: StepVerifier,
        upstream_outputs: Dict[str, Optional[Dict[str, Any]]],
    ) -> LiveStepTrace:
        prompt = prompt_builder(upstream_outputs)
        eligible = [m for m in self.catalog if m.tier >= start_tier]
        if not eligible:
            eligible = [self.catalog[-1]]

        tiers_tried: List[int] = []
        total_lat = 0.0
        total_cost = 0.0
        total_neurons = 0.0
        last_raw = ""
        last_v = VerificationResult(False, 0.0, "none", "unexecuted")

        for m in eligible:
            tiers_tried.append(m.tier)
            model_id = m.model_id or m.name
            resp: ModelResponse = self.adapter.complete(
                model_id=model_id,
                system_prompt=self.system_prompt,
                user_prompt=prompt,
                max_tokens=400,
            )
            if self.inter_call_sleep_sec > 0:
                time.sleep(self.inter_call_sleep_sec)

            total_lat += resp.elapsed_sec
            call_cost = (
                resp.cost_usd
                if resp.cost_usd > 0
                else m.expected_cost(resp.prompt_tokens or 350, resp.completion_tokens or 90)
            )
            total_cost += call_cost
            total_neurons += resp.neurons
            last_raw = resp.content

            if not resp.ok:
                last_v = VerificationResult(
                    False, 0.0, "adapter", f"api_error:{resp.error}"
                )
                continue

            v_res = verifier(resp.content, upstream_outputs)
            total_lat += v_res.latency_sec
            total_cost += v_res.cost_usd
            last_v = v_res
            if v_res.passed:
                return LiveStepTrace(
                    node_id=node_id,
                    start_tier=start_tier,
                    final_tier=m.tier,
                    tiers_tried=tiers_tried,
                    verifier_passed=True,
                    verifier_reason=v_res.reason,
                    wall_latency_sec=total_lat,
                    total_cost_usd=total_cost,
                    total_neurons=total_neurons,
                    raw_output=last_raw,
                    parsed_payload=v_res.parsed_payload,
                    escalated_to_human=False,
                )

        return LiveStepTrace(
            node_id=node_id,
            start_tier=start_tier,
            final_tier=tiers_tried[-1],
            tiers_tried=tiers_tried,
            verifier_passed=False,
            verifier_reason=last_v.reason,
            wall_latency_sec=total_lat,
            total_cost_usd=total_cost,
            total_neurons=total_neurons,
            raw_output=last_raw,
            parsed_payload=last_v.parsed_payload,
            escalated_to_human=True,
        )

    def execute(
        self,
        dag: WorkflowDAG,
        prompt_builders: Dict[str, PromptBuilder],
        verifiers: Dict[str, StepVerifier],
        start_tiers: Optional[Dict[str, int]] = None,
        router: Optional[SlackAwareRouter] = None,
        strategy_name: str = "or_acp",
    ) -> LiveWorkflowTrace:
        """Execute the full DAG level-by-level and compute true critical-path wall time."""
        if start_tiers is None:
            r = router or SlackAwareRouter(self.catalog)
            decision = r.route(dag)
            chosen = {nid: m.tier for nid, m in decision.assignments.items()}
        else:
            chosen = dict(start_tiers)

        # Compute parallel topological levels
        unit_durations = {nid: 1.0 for nid in dag.nodes}
        topo = compute_cpm_schedule(dag, unit_durations)

        steps: Dict[str, LiveStepTrace] = {}
        outputs: Dict[str, Optional[Dict[str, Any]]] = {}
        node_finish: Dict[str, float] = {}

        for level in topo.parallel_levels:
            if self.max_workers > 1 and len(level) > 1:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(level))) as pool:
                    futs = {
                        nid: pool.submit(
                            self._run_node,
                            nid,
                            chosen[nid],
                            prompt_builders[nid],
                            verifiers[nid],
                            dict(outputs),
                        )
                        for nid in level
                    }
                    level_results = {nid: f.result() for nid, f in futs.items()}
            else:
                level_results = {
                    nid: self._run_node(
                        nid,
                        chosen[nid],
                        prompt_builders[nid],
                        verifiers[nid],
                        dict(outputs),
                    )
                    for nid in level
                }

            for nid, trace in level_results.items():
                steps[nid] = trace
                outputs[nid] = trace.parsed_payload
                dep_end = max((node_finish[d] for d in dag.nodes[nid].dependencies), default=0.0)
                node_finish[nid] = dep_end + trace.wall_latency_sec

        dag_wall_sec = max(node_finish.values(), default=0.0)
        tot_cost = sum(s.total_cost_usd for s in steps.values())
        tot_neurons = sum(s.total_neurons for s in steps.values())
        handoffs = sum(1 for s in steps.values() if s.escalated_to_human)

        return LiveWorkflowTrace(
            workflow_id=dag.workflow_id,
            strategy=strategy_name,
            wall_latency_sec=dag_wall_sec,
            total_cost_usd=tot_cost,
            total_neurons=tot_neurons,
            sla_violated=dag_wall_sec > dag.sla_latency_sec,
            human_handoffs=handoffs,
            steps=steps,
        )
