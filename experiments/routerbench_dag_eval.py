"""
Stage 3 Evaluation (v3 — Non-Oracle Public RouterBench 500-DAG Replay):
Replays 500 6-node multi-agent DAG workflows from public `withmartian/routerbench`
(36,497 real prompts across Mistral-7B, Mixtral-8x7B, and GPT-4-1106-preview).

Key v3 improvements over v2:
  1. Removes the unrealistic 100% oracle verifier: explicitly evaluates a sweep over
     verifier False-Negative Rate FNR in {0.00 [oracle upper bound], 0.15, 0.30, 0.45}
     on semantic/hard-to-verify steps, while deterministic/schema steps retain FNR=0.0.
  2. Makes FrugalGPT (`Always T0`) and `Direct T1 / T2` the primary competitors.
  3. Routes OR-ACP WITHOUT hand-coded per-step difficulty (`use_difficulty_prior=False`),
     relying solely on observable DAG slack and step verifier FNR.
  4. Calibrates SLA (`24.0s`) so SLA compliance meaningfully separates strategies.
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
    VerifierType,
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

    pools = {
        "easy": df[df["eval_name"].isin(["hellaswag", "winogrande"])].reset_index(drop=True),
        "medium": df[
            df["eval_name"].isin(
                ["arc-challenge", "mmlu-professional-law", "mmlu-high-school-macroeconomics"]
            )
        ].reset_index(drop=True),
        "hard": df[df["eval_name"].isin(["grade-school-math", "mbpp"])].reset_index(drop=True),
    }

    catalog: List[ModelSpec] = []
    for m_name, tier, lat_mu, lat_sd in RB_MODELS:
        mean_acc = float(df[m_name].mean())
        mean_cost = float(df[f"{m_name}|total_cost"].mean())
        pe = float(pools["easy"][m_name].mean())
        pm = float(pools["medium"][m_name].mean())
        ph = float(pools["hard"][m_name].mean())
        catalog.append(
            ModelSpec(
                name=m_name,
                tier=tier,
                cost_per_1k_input=mean_cost,
                cost_per_1k_output=0.0,
                base_latency_sec=lat_mu,
                latency_std_sec=lat_sd,
                base_reliability=min(0.99, max(0.25, mean_acc)),
                band_pass_rates=(pe, pm, ph),
            )
        )
    return pools, catalog


def sample_rb_dag(
    wf_idx: int,
    pools: Dict[str, pd.DataFrame],
    rng: np.random.Generator,
    semantic_fnr: float,
    error_penalty_usd: float = 2.0,
) -> tuple[WorkflowDAG, Dict[str, pd.Series]]:
    picks = {
        "n1_entry": pools["easy"].iloc[int(rng.integers(0, len(pools["easy"])))],
        "n2_analyze": pools["medium"].iloc[int(rng.integers(0, len(pools["medium"])))],
        "n3_slack_a": pools["easy"].iloc[int(rng.integers(0, len(pools["easy"])))],
        "n4_reason": pools["hard"].iloc[int(rng.integers(0, len(pools["hard"])))],
        "n5_slack_b": pools["medium"].iloc[int(rng.integers(0, len(pools["medium"])))],
        "n6_commit": pools["hard"].iloc[int(rng.integers(0, len(pools["hard"])))],
    }

    # Observable workflow structure ONLY (no hidden difficulty oracle passed to OR-ACP):
    # - n1_entry, n3_slack_a, n5_slack_b: deterministically verifiable steps (FNR = 0.0)
    # - n2_analyze, n4_reason, n6_commit: semantic / high-stakes steps (FNR = semantic_fnr)
    nodes = [
        TaskNode(
            "n1_entry",
            "Entry Parse",
            (),
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=0.0,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n2_analyze",
            "Domain Analysis",
            ("n1_entry",),
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.SELF_CONFIDENCE,
            verifier_fnr=semantic_fnr,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n3_slack_a",
            "Parallel Lookup A",
            ("n1_entry",),
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=0.0,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n4_reason",
            "Critical Reasoning",
            ("n2_analyze",),
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.SELF_CONFIDENCE,
            verifier_fnr=semantic_fnr,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n5_slack_b",
            "Parallel Lookup B",
            ("n1_entry",),
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=0.0,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n6_commit",
            "Final Synthesis & Commit",
            ("n3_slack_a", "n4_reason", "n5_slack_b"),
            input_tokens=1000,
            output_tokens=0,
            has_side_effect=True,
            verifier_type=VerifierType.SELF_CONFIDENCE,
            verifier_fnr=semantic_fnr,
            error_penalty_usd=error_penalty_usd * 1.5,
        ),
    ]
    dag = WorkflowDAG.from_nodes(
        workflow_id=f"rb_{wf_idx:04d}",
        nodes=nodes,
        sla_latency_sec=24.0,
        cost_budget_usd=0.08,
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
    error_penalty_usd: float = 2.0,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    # NO difficulty oracle: OR-ACP routes purely from observable DAG slack + verifier FNR!
    router = SlackAwareRouter(catalog, use_difficulty_prior=False)
    mdp = MDPEscalationPolicy(
        catalog,
        max_ai_attempts=3,
        latency_penalty_per_sec=0.004,
        base_risk_penalty_usd=error_penalty_usd,
        side_effect_risk_penalty_usd=error_penalty_usd * 3.0,
    )
    hq = HumanOperatorQueue(
        num_operators=8,
        mean_service_time_sec=45.0,
        human_hourly_cost_usd=18.0,
        human_reliability=0.98,
    )

    lats: List[float] = []
    llm_costs: List[float] = []
    op_costs: List[float] = []
    wf_exact_pass = 0
    step_passes = 0
    step_total = 0
    silent_errors = 0
    sla_viols = 0
    hitl_total = 0
    ai_escalations = 0

    for (dag, rows), arr in zip(dags_and_rows, arrivals):
        if strategy == "Direct_T0_Mistral":
            assignments = {nid: catalog[0] for nid in dag.nodes}
        elif strategy == "Direct_T1_Mixtral":
            assignments = {nid: catalog[1] for nid in dag.nodes}
        elif strategy == "Direct_T2_GPT4":
            assignments = {nid: catalog[2] for nid in dag.nodes}
        elif strategy == "FrugalGPT_AlwaysT0":
            assignments = {nid: catalog[0] for nid in dag.nodes}
        elif strategy == "StaticHITL_NoCascade":
            assignments = {nid: catalog[1] if node.verifier_fnr > 0 else catalog[0] for nid, node in dag.nodes.items()}
        elif strategy in ("Ablation_CPM_Only", "OR_ACP_Full"):
            dec = router.route(dag)
            assignments = dec.assignments
        else:
            raise ValueError(strategy)

        sched = compute_cpm_schedule(dag, {nid: assignments[nid].base_latency_sec for nid in dag.nodes})

        finish_off: Dict[str, float] = {}
        wf_llm_cost = 0.0
        wf_op_cost = 0.0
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
                real_cost = float(row[f"{curr_m.name}|total_cost"])
                real_score = float(row[curr_m.name])
                wf_llm_cost += real_cost
                wf_op_cost += real_cost

                if real_score >= 0.5:
                    node_ok = True
                    step_passes += 1
                    break

                # Non-oracle verification: if the step's verifier misses this wrong output
                # (with probability verifier_fnr), it slips through as a SILENT ERROR!
                if strategy in ("Direct_T0_Mistral", "Direct_T1_Mixtral", "Direct_T2_GPT4"):
                    silent_errors += 1
                    break

                if node.verifier_fnr > 0.0 and rng.random() < node.verifier_fnr:
                    silent_errors += 1
                    break

                # Verifier caught the error -> apply escalation policy
                now_abs = float(arr) + start_off + step_lat
                nxt = _next_tier(curr_m, catalog)

                if strategy == "StaticHITL_NoCascade":
                    svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                    step_lat += hq.enqueue(now_abs, svc)
                    wf_op_cost += hq.direct_ticket_cost_usd()
                    hitl_total += 1
                    if rng.random() < hq.human_reliability:
                        node_ok = True
                        step_passes += 1
                    else:
                        silent_errors += 1
                    break

                elif strategy in ("FrugalGPT_AlwaysT0", "Ablation_CPM_Only"):
                    if nxt is not None and nxt.tier not in tried_tiers:
                        curr_m = nxt
                        ai_escalations += 1
                    else:
                        svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                        step_lat += hq.enqueue(now_abs, svc)
                        wf_op_cost += hq.direct_ticket_cost_usd()
                        hitl_total += 1
                        if rng.random() < hq.human_reliability:
                            node_ok = True
                            step_passes += 1
                        else:
                            silent_errors += 1
                        break

                elif strategy == "OR_ACP_Full":
                    rem_b = max(0.0, dag.cost_budget_usd - wf_llm_cost)
                    edec = mdp.decide(node, curr_m, attempts, now_abs, hq, rem_b)
                    if edec.action in (EscalationAction.ESCALATE_MODEL, EscalationAction.RETRY_SAME) and nxt is not None and nxt.tier not in tried_tiers:
                        curr_m = nxt
                        ai_escalations += 1
                    else:
                        svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                        step_lat += hq.enqueue(now_abs, svc)
                        wf_op_cost += hq.direct_ticket_cost_usd()
                        hitl_total += 1
                        if rng.random() < hq.human_reliability:
                            node_ok = True
                            step_passes += 1
                        else:
                            silent_errors += 1
                        break

            if not node_ok:
                wf_ok = False
            finish_off[nid] = start_off + step_lat

        wf_lat = max(finish_off.values())
        lats.append(wf_lat)
        llm_costs.append(wf_llm_cost)
        op_costs.append(wf_op_cost)
        if wf_ok:
            wf_exact_pass += 1
        if wf_lat > dag.sla_latency_sec:
            sla_viols += 1

    assert hq.peak_backlog <= hq.total_escalations
    tot_op = float(np.sum(op_costs))
    gen_cost = tot_op + silent_errors * error_penalty_usd

    return {
        "n_workflows": len(dags_and_rows),
        "step_accuracy_pct": round(100.0 * step_passes / step_total, 2),
        "workflow_success_pct": round(100.0 * wf_exact_pass / len(dags_and_rows), 1),
        "silent_errors": silent_errors,
        "llm_cost_usd": round(float(np.sum(llm_costs)), 2),
        "total_op_cost_usd": round(tot_op, 2),
        "generalized_cost_usd": round(gen_cost, 2),
        "p50_latency_sec": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_sec": round(float(np.percentile(lats, 95)), 2),
        "sla_violation_pct": round(100.0 * sla_viols / len(dags_and_rows), 1),
        "ai_escalations": ai_escalations,
        "human_handoffs": hitl_total,
        "peak_human_backlog": int(hq.peak_backlog),
    }


def plot_routerbench_v3(fnr_sweep: Dict[str, Dict[str, Dict[str, float]]], main_res: Dict[str, Dict[str, float]], out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=220)

    # Panel A: Workflow Success (%) vs Verifier False-Negative Rate (FNR)
    fnrs = sorted(float(k) for k in fnr_sweep.keys())
    series = [
        ("FrugalGPT_AlwaysT0", "FrugalGPT (Always T0)", "#0284c7", "o", "--"),
        ("Direct_T1_Mixtral", "Direct T1 (Mixtral-8x7B)", "#f59e0b", "^", ":"),
        ("Direct_T2_GPT4", "Direct T2 (GPT-4, no HITL)", "#64748b", "s", ":"),
        ("OR_ACP_Full", "OR-ACP (Ours)", "#059669", "D", "-"),
    ]
    for key, label, color, marker, ls in series:
        ys = [fnr_sweep[f"{f:.2f}"][key]["workflow_success_pct"] for f in fnrs]
        axes[0].plot(
            [f * 100 for f in fnrs],
            ys,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.2 if key == "OR_ACP_Full" else 1.7,
            markersize=6,
        )
    axes[0].axvline(0, color="#94a3b8", linestyle=":", linewidth=1.0)
    axes[0].annotate(
        "Oracle regime (FNR=0%):\nFrugalGPT matches OR-ACP",
        xy=(0.4, 98.5),
        xytext=(7, 74),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"),
    )
    axes[0].set_title("A. End-to-End Success Under Imperfect Verification", fontweight="bold")
    axes[0].set_xlabel("Verifier False-Negative Rate on Semantic Steps (%)")
    axes[0].set_ylabel("500-DAG Workflow Success (%)")
    axes[0].set_ylim(-2, 106)
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.0, loc="lower left", bbox_to_anchor=(0.01, 0.08))

    # Panel B: Generalized Cost (LLM + Human + Silent-Error Penalty) at realistic FNR=30%
    names = [
        ("Direct_T2_GPT4", "Direct T2\n(GPT-4)"),
        ("StaticHITL_NoCascade", "Static\nHITL"),
        ("FrugalGPT_AlwaysT0", "FrugalGPT\n(T0 Casc.)"),
        ("Ablation_CPM_Only", "Ablation\n(Verif+CPM)"),
        ("OR_ACP_Full", "OR-ACP\n(Ours)"),
    ]
    labels = [lbl for _, lbl in names]
    op_vals = [main_res[k]["total_op_cost_usd"] for k, _ in names]
    err_vals = [main_res[k]["generalized_cost_usd"] - main_res[k]["total_op_cost_usd"] for k, _ in names]
    x = np.arange(len(names))
    b1 = axes[1].bar(x, op_vals, width=0.56, label="LLM + Human Ops Cost ($)", color="#334155")
    b2 = axes[1].bar(x, err_vals, width=0.56, bottom=op_vals, label="Silent-Error Penalty ($2/err)", color="#ef4444", alpha=0.85)
    for i, (ov, ev) in enumerate(zip(op_vals, err_vals)):
        tot = ov + ev
        axes[1].text(i, tot + 18, f"${tot:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_title("B. Total Generalized Cost at Realistic FNR = 30%", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.3)
    axes[1].set_ylabel("500-DAG Generalized Cost (USD)")
    axes[1].set_ylim(0, max(ov + ev for ov, ev in zip(op_vals, err_vals)) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.2, loc="upper right")

    fig.suptitle(
        "Public RouterBench 500-DAG Replay Without Oracle Verification (Mistral-7B / Mixtral-8x7B / GPT-4)",
        fontweight="bold",
        fontsize=11,
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_routerbench_pareto.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"RouterBench pickle missing at {DATA_PATH}")

    pools, catalog = load_routerbench_pools()
    print("Loaded RouterBench pools:", {k: len(v) for k, v in pools.items()})

    n_wf = 500
    strategies = [
        "Direct_T0_Mistral",
        "Direct_T1_Mixtral",
        "Direct_T2_GPT4",
        "StaticHITL_NoCascade",
        "FrugalGPT_AlwaysT0",
        "Ablation_CPM_Only",
        "OR_ACP_Full",
    ]
    fnr_values = [0.00, 0.15, 0.30, 0.45]
    fnr_sweep: Dict[str, Dict[str, Dict[str, float]]] = {}

    for fnr in fnr_values:
        rng_sample = np.random.default_rng(2026)
        dags_and_rows = [sample_rb_dag(i, pools, rng_sample, semantic_fnr=fnr) for i in range(n_wf)]
        arrivals = np.cumsum(rng_sample.exponential(60.0 / 14.0, size=n_wf))
        fnr_key = f"{fnr:.2f}"
        fnr_sweep[fnr_key] = {}
        print(f"\n=== ROUTERBENCH 500-DAG REPLAY @ FNR = {fnr*100:.0f}% ===")
        for s in strategies:
            # Common Random Numbers (CRN): same seed per strategy eliminates Monte Carlo jitter
            res = run_strategy(dags_and_rows, arrivals, catalog, s, seed=7000)
            fnr_sweep[fnr_key][s] = res
            print(
                f"  {s:<22} Succ={res['workflow_success_pct']:>5.1f}% | Silent={res['silent_errors']:>4d} | "
                f"LLM=${res['llm_cost_usd']:>5.2f} | Ops=${res['total_op_cost_usd']:>6.2f} | "
                f"Gen=${res['generalized_cost_usd']:>7.2f} | p95={res['p95_latency_sec']:>6.1f}s | "
                f"SLAViol={res['sla_violation_pct']:>5.1f}% | HITL={res['human_handoffs']:>4d} | PeakQ={res['peak_human_backlog']:>3d}"
            )

    results_dir = ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    main_res = fnr_sweep["0.30"]
    out = {
        "primary_fnr": 0.30,
        "oracle_fnr_00": fnr_sweep["0.00"],
        "policies_fnr_30": main_res,
        "fnr_sweep": fnr_sweep,
    }
    (results_dir / "routerbench_dag_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_routerbench_v3(fnr_sweep, main_res, results_dir)
    print(f"\nSaved non-oracle RouterBench results & fig3 to {results_dir}")


if __name__ == "__main__":
    main()
