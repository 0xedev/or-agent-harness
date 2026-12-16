"""
Layer 2 Evaluation (v2 — Audited, Fair Baselines & Ablations):
Public RouterBench Multi-Agent DAG Replay (withmartian/routerbench).

Composes 500 real 6-node multi-agent DAG workflows directly from RouterBench's 36,497
pre-recorded prompts across 3 real heterogeneous LLM tiers:
  - Tier 0 (Economy):  mistralai/mistral-7b-chat
  - Tier 1 (Balanced): mistralai/mixtral-8x7b-chat
  - Tier 2 (Frontier): gpt-4-1106-preview

Evaluates 6 honest strategies (with realistic 98% human accuracy and exact ticket counts):
  1. AllEconomy_Mistral7B    : Single-shot Mistral-7B (no escalation)
  2. AllFrontier_GPT4        : Single-shot GPT-4 (no escalation; shows trajectory collapse)
  3. StaticHITL_NoCascade    : DAG-blind router + static early HITL on high-risk failures
  4. Cascade2026_DAGBlind    : STRONG 2026 baseline — DAG-blind router + full T0->T1->T2 cascade
  5. Ablation_CPM_Only       : CPM slack-aware router + full T0->T1->T2 cascade (no queue MDP)
  6. OR_ACP_Full (Ours)      : CPM slack-aware router + M/M/c queue-aware MDP escalation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from or_harness import (
    EscalationAction,
    HumanOperatorQueue,
    MDPEscalationPolicy,
    ModelSpec,
    SlackAwareRouter,
    TaskNode,
    WorkflowDAG,
    compute_cpm_schedule,
)

DATA_PATH = ROOT / "experiments" / "data" / "routerbench_0shot.pkl"

RB_MODELS = [
    ("mistralai/mistral-7b-chat", 0, 1.4, 0.30),
    ("mistralai/mixtral-8x7b-chat", 1, 2.2, 0.45),
    ("gpt-4-1106-preview", 2, 3.8, 0.75),
]


def load_routerbench_pools() -> tuple[Dict[str, pd.DataFrame], List[ModelSpec]]:
    df = pd.read_pickle(DATA_PATH)
    cols = []
    for m, _, _, _ in RB_MODELS:
        cols.extend([m, f"{m}|total_cost"])
    df = df.dropna(subset=cols).copy()

    catalog: List[ModelSpec] = []
    for m_name, tier, lat_mu, lat_sd in RB_MODELS:
        mean_acc = float(df[m_name].mean())
        mean_cost = float(df[f"{m_name}|total_cost"].mean())
        catalog.append(
            ModelSpec(
                name=m_name,
                tier=tier,
                cost_per_1k_input=mean_cost,
                cost_per_1k_output=0.0,
                base_latency_sec=lat_mu,
                latency_std_sec=lat_sd,
                base_reliability=min(0.99, max(0.45, mean_acc)),
            )
        )

    pools = {
        "easy": df[df["eval_name"].isin(["hellaswag", "winogrande"])].reset_index(drop=True),
        "medium": df[
            df["eval_name"].isin(["arc-challenge", "mmlu-professional-law", "mmlu-high-school-macroeconomics"])
        ].reset_index(drop=True),
        "hard": df[df["eval_name"].isin(["grade-school-math", "mbpp"])].reset_index(drop=True),
    }
    return pools, catalog


def sample_rb_dag(
    wf_idx: int, pools: Dict[str, pd.DataFrame], rng: np.random.Generator
) -> tuple[WorkflowDAG, Dict[str, pd.Series]]:
    picks = {
        "n1_entry": pools["easy"].iloc[int(rng.integers(0, len(pools["easy"])))],
        "n2_analyze": pools["medium"].iloc[int(rng.integers(0, len(pools["medium"])))],
        "n3_slack_a": pools["easy"].iloc[int(rng.integers(0, len(pools["easy"])))],
        "n4_reason": pools["hard"].iloc[int(rng.integers(0, len(pools["hard"])))],
        "n5_slack_b": pools["medium"].iloc[int(rng.integers(0, len(pools["medium"])))],
        "n6_commit": pools["hard"].iloc[int(rng.integers(0, len(pools["hard"])))],
    }

    nodes = [
        TaskNode("n1_entry", "Entry Parse", (), difficulty=0.25, input_tokens=1000, output_tokens=0),
        TaskNode("n2_analyze", "Domain Analysis", ("n1_entry",), difficulty=0.55, input_tokens=1000, output_tokens=0),
        TaskNode("n3_slack_a", "Parallel Context A", ("n1_entry",), difficulty=0.25, input_tokens=1000, output_tokens=0),
        TaskNode("n4_reason", "Critical Math/Code", ("n2_analyze",), difficulty=0.82, input_tokens=1000, output_tokens=0),
        TaskNode("n5_slack_b", "Parallel Context B", ("n1_entry",), difficulty=0.50, input_tokens=1000, output_tokens=0),
        TaskNode(
            "n6_commit",
            "Final Verification & Commit",
            ("n3_slack_a", "n4_reason", "n5_slack_b"),
            difficulty=0.85,
            input_tokens=1000,
            output_tokens=0,
            has_side_effect=True,
        ),
    ]
    dag = WorkflowDAG.from_nodes(
        workflow_id=f"rb_{wf_idx:04d}",
        nodes=nodes,
        sla_latency_sec=14.5,
        cost_budget_usd=0.045,
    )
    return dag, picks


def _next_tier(curr: ModelSpec, catalog: List[ModelSpec]) -> ModelSpec | None:
    for m in catalog:
        if m.tier > curr.tier:
            return m
    return None


def run_strategy(
    dags_and_rows: List[tuple[WorkflowDAG, Dict[str, pd.Series]]],
    arrivals: np.ndarray,
    catalog: List[ModelSpec],
    strategy: str,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    router = SlackAwareRouter(catalog, reliability_target=0.80)
    mdp = MDPEscalationPolicy(
        catalog,
        max_ai_attempts=3,
        latency_penalty_per_sec=0.004,
        base_risk_penalty_usd=0.60,
        side_effect_risk_penalty_usd=6.00,
    )
    hq = HumanOperatorQueue(
        num_operators=8,
        mean_service_time_sec=45.0,
        human_hourly_cost_usd=18.0,
        human_reliability=0.98,
    )

    lats: List[float] = []
    llm_costs: List[float] = []
    total_costs: List[float] = []
    wf_exact_pass = 0
    step_passes = 0
    step_total = 0
    sla_viols = 0
    hitl_total = 0
    ai_escalations = 0
    early_hitl_idle = 0

    for (dag, rows), arr in zip(dags_and_rows, arrivals):
        if strategy == "AllFrontier_GPT4":
            assignments = {nid: catalog[2] for nid in dag.nodes}
            sched = compute_cpm_schedule(dag, {nid: catalog[2].base_latency_sec for nid in dag.nodes})
        elif strategy == "AllEconomy_Mistral7B":
            assignments = {nid: catalog[0] for nid in dag.nodes}
            sched = compute_cpm_schedule(dag, {nid: catalog[0].base_latency_sec for nid in dag.nodes})
        elif strategy == "Cascade2026_AlwaysT0":
            assignments = {nid: catalog[0] for nid in dag.nodes}
            sched = compute_cpm_schedule(dag, {nid: catalog[0].base_latency_sec for nid in dag.nodes})
        elif strategy in ("StaticHITL_NoCascade", "Cascade2026_DAGBlind"):
            assignments = {}
            for nid, node in dag.nodes.items():
                if node.has_side_effect or node.difficulty >= 0.75:
                    assignments[nid] = catalog[2]
                elif node.difficulty >= 0.45:
                    assignments[nid] = catalog[1]
                else:
                    assignments[nid] = catalog[0]
            sched = compute_cpm_schedule(dag, {nid: assignments[nid].base_latency_sec for nid in dag.nodes})
        elif strategy in ("Ablation_CPM_Only", "OR_ACP_Full"):
            dec = router.route(dag)
            assignments = dec.assignments
            sched = dec.schedule
        else:
            raise ValueError(strategy)

        finish_off: Dict[str, float] = {}
        wf_llm_cost = 0.0
        wf_total_cost = 0.0
        wf_ok = True

        for nid in sched.topological_order:
            node = dag.nodes[nid]
            row = rows[nid]
            start_off = max((finish_off[d] for d in node.dependencies), default=0.0)
            curr_m = assignments[nid]
            step_lat = 0.0
            attempts = 0
            node_ok = False
            step_total += 1
            tried_tiers = set()

            while attempts < 3:
                attempts += 1
                tried_tiers.add(curr_m.tier)
                step_lat += float(max(0.4, rng.normal(curr_m.base_latency_sec, curr_m.latency_std_sec)))
                # Exact pre-recorded RouterBench USD cost and score
                real_cost = float(row[f"{curr_m.name}|total_cost"])
                real_score = float(row[curr_m.name])
                wf_llm_cost += real_cost
                wf_total_cost += real_cost

                if real_score >= 0.5:
                    node_ok = True
                    step_passes += 1
                    break

                now_abs = float(arr) + start_off + step_lat
                nxt = _next_tier(curr_m, catalog)

                if strategy in ("AllEconomy_Mistral7B", "AllFrontier_GPT4"):
                    break

                elif strategy == "StaticHITL_NoCascade":
                    # Static HITL without model cascading
                    svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                    step_lat += hq.enqueue(now_abs, svc)
                    wf_total_cost += hq.direct_ticket_cost_usd()
                    hitl_total += 1
                    if rng.random() < hq.human_reliability:
                        node_ok = True
                        step_passes += 1
                    break

                elif strategy in ("Cascade2026_AlwaysT0", "Cascade2026_DAGBlind", "Ablation_CPM_Only"):
                    # Fair 2026 cascade: always escalate to next untested LLM tier first;
                    # only hand off to human after Frontier fails.
                    if nxt is not None and nxt.tier not in tried_tiers:
                        curr_m = nxt
                        ai_escalations += 1
                    else:
                        svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                        step_lat += hq.enqueue(now_abs, svc)
                        wf_total_cost += hq.direct_ticket_cost_usd()
                        hitl_total += 1
                        if rng.random() < hq.human_reliability:
                            node_ok = True
                            step_passes += 1
                        break

                elif strategy == "OR_ACP_Full":
                    # On static RouterBench rows, retrying the exact same model gives the exact
                    # same deterministic failure, so restrict AI recovery to untested higher tiers.
                    rem_b = max(0.0, dag.cost_budget_usd - wf_llm_cost)
                    edec = mdp.decide(node, curr_m, attempts, now_abs, hq, rem_b)
                    if edec.action == EscalationAction.ESCALATE_MODEL and nxt is not None and nxt.tier not in tried_tiers:
                        curr_m = nxt
                        ai_escalations += 1
                    elif edec.action == EscalationAction.RETRY_SAME and nxt is not None and nxt.tier not in tried_tiers:
                        curr_m = nxt
                        ai_escalations += 1
                    else:
                        if nxt is not None and nxt.tier not in tried_tiers:
                            early_hitl_idle += 1
                        svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                        step_lat += hq.enqueue(now_abs, svc)
                        wf_total_cost += hq.direct_ticket_cost_usd()
                        hitl_total += 1
                        if rng.random() < hq.human_reliability:
                            node_ok = True
                            step_passes += 1
                        break

            if not node_ok:
                wf_ok = False
            finish_off[nid] = start_off + step_lat

        wf_lat = max(finish_off.values())
        lats.append(wf_lat)
        llm_costs.append(wf_llm_cost)
        total_costs.append(wf_total_cost)
        if wf_ok:
            wf_exact_pass += 1
        if wf_lat > dag.sla_latency_sec:
            sla_viols += 1

    assert hq.peak_backlog <= hq.total_escalations, "Invariant violated: peak_backlog > total_escalations"

    return {
        "n_workflows": len(dags_and_rows),
        "step_accuracy_pct": round(100.0 * step_passes / step_total, 2),
        "workflow_success_pct": round(100.0 * wf_exact_pass / len(dags_and_rows), 2),
        "llm_cost_usd": round(float(np.sum(llm_costs)), 2),
        "total_cost_usd": round(float(np.sum(total_costs)), 2),
        "p50_latency_sec": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_sec": round(float(np.percentile(lats, 95)), 2),
        "sla_violation_pct": round(100.0 * sla_viols / len(dags_and_rows), 1),
        "ai_escalations": ai_escalations,
        "human_handoffs": hitl_total,
        "early_hitl_when_idle": early_hitl_idle,
        "peak_human_backlog": int(hq.peak_backlog),
    }


def plot_routerbench(summary: Dict[str, Dict[str, float]], out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    keys = [
        "AllFrontier_GPT4",
        "StaticHITL_NoCascade",
        "Cascade2026_AlwaysT0",
        "Cascade2026_DAGBlind",
        "OR_ACP_Full",
    ]
    labels = [
        "GPT-4\n(No HITL)",
        "Static\nHITL",
        "Frugal\n(T0)",
        "DAG-Blind\nCascade",
        "OR-ACP\n(Ours)",
    ]
    colors = ["#64748b", "#d97706", "#0891b2", "#2563eb", "#0f4c35"]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6), dpi=220)
    llm_c = [summary[k]["llm_cost_usd"] for k in keys]
    tot_c = [summary[k]["total_cost_usd"] for k in keys]
    p95 = [summary[k]["p95_latency_sec"] for k in keys]

    axes[0].bar(labels, llm_c, color=colors, width=0.55)
    axes[0].set_title("LLM Token Cost Only — 500 DAGs ($)", fontweight="bold")
    axes[0].set_ylabel("USD ($)")
    for i, v in enumerate(llm_c):
        axes[0].text(i, v + max(llm_c) * 0.025, f"${v:.2f}", ha="center", fontsize=8, fontweight="bold")

    axes[1].bar(labels, tot_c, color=colors, width=0.55)
    axes[1].set_title("Total Cost (LLM + Human Wages, $)", fontweight="bold")
    axes[1].set_ylabel("USD ($)")
    for i, v in enumerate(tot_c):
        axes[1].text(i, v + max(tot_c) * 0.025, f"${v:.1f}", ha="center", fontsize=8, fontweight="bold")

    axes[2].bar(labels, p95, color=colors, width=0.55)
    axes[2].set_title("p95 End-to-End Latency (s, 8 Ops)", fontweight="bold")
    axes[2].set_ylabel("Seconds")
    for i, v in enumerate(p95):
        axes[2].text(i, v + max(p95) * 0.025, f"{v:.0f}s", ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_routerbench_pareto.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    pools, catalog = load_routerbench_pools()
    rng = np.random.default_rng(2026)
    n_wf = 500
    dags_and_rows = [sample_rb_dag(i, pools, rng) for i in range(n_wf)]
    arrivals = np.cumsum(rng.exponential(60.0 / 12.0, size=n_wf))

    strategies = [
        "AllEconomy_Mistral7B",
        "AllFrontier_GPT4",
        "StaticHITL_NoCascade",
        "Cascade2026_AlwaysT0",
        "Cascade2026_DAGBlind",
        "Ablation_CPM_Only",
        "OR_ACP_Full",
    ]
    summary = {s: run_strategy(dags_and_rows, arrivals, catalog, s, seed=77) for s in strategies}

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "routerbench_dag_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_routerbench(summary, out_dir)

    print("\n=== AUDITED ROUTERBENCH 500-DAG REPLAY (8 Ops, 98% Human Acc, Fair Cascade Baseline) ===")
    hdr = f"{'Strategy':<24} {'LLMCost':>8} {'TotCost':>8} {'WfSucc':>7} {'p50(s)':>7} {'p95(s)':>8} {'HITL':>6} {'PeakQ':>6} {'EarlyH':>6}"
    print(hdr)
    print("-" * len(hdr))
    for k, m in summary.items():
        print(
            f"{k:<24} {m['llm_cost_usd']:>8.2f} {m['total_cost_usd']:>8.2f} "
            f"{m['workflow_success_pct']:>6.1f}% {m['p50_latency_sec']:>7.1f} "
            f"{m['p95_latency_sec']:>8.1f} {m['human_handoffs']:>6d} {m['peak_human_backlog']:>6d} "
            f"{m['early_hitl_when_idle']:>6d}"
        )


if __name__ == "__main__":
    main()
