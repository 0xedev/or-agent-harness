"""
Stage 4 Evaluation (v3 — Live-Calibrated Stress Test, Calibrated SLAs & 2D Regime Phase Map):

Loads measured latencies, std-devs, Neuron cost ratios, difficulty-band accuracy,
AND empirical non-oracle verifier false-negative rates DIRECTLY from
`experiments/results/live_cloudflare_eval_v3.json` (0 API errors).

Key v3 upgrades:
  1. Fair apples-to-apples baselines (all policies include the standard idempotent
     outbox guardrail; FrugalGPT and Direct T1/T2 are primary competitors).
  2. Calibrated SLA (`22.0s`, ~1.5x single-shot critical path) so SLA compliance
     genuinely separates strategies instead of saturating at 65-68%.
  3. Non-oracle verification: deterministic/schema steps have low FNR while semantic
     and policy steps carry the empirical Small-Model FNR measured in Stage 1.
  4. 2D Operating-Regime Phase Map (`fig2_regime_phase_map.png`): sweeps arrival
     rate (4 -> 28 wf/min) x silent-error penalty ($0.25 -> $25) and honestly maps
     which strategy (`FrugalGPT`, `Direct_T1`, `StaticHITL`, `OR_ACP`) achieves
     lowest total generalized cost in every region.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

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

LIVE_CF_PATH = ROOT / "experiments" / "results" / "live_cloudflare_eval_v3.json"


def load_calibrated_catalog() -> tuple[List[ModelSpec], Dict[str, float]]:
    """Build empirical 3-tier catalog and verifier FNRs from live_cloudflare_eval_v3.json."""
    raw_all = json.loads(LIVE_CF_PATH.read_text(encoding="utf-8"))
    raw = raw_all["summary"]
    va = raw_all.get("verifier_analysis", {})

    for alias, s in raw.items():
        if s.get("api_errors", 0) != 0:
            raise RuntimeError(f"Calibration data for {alias} has {s['api_errors']} API errors!")

    # Scale real Cloudflare Neuron ratios to standard managed enterprise API rates
    # (Tier 0 = $0.0015/call; Tier 1 and Tier 2 scaled strictly by measured Neuron ratios)
    base_t0_neurons = raw["cf-llama-3.2-3b"]["mean_neurons_per_call"]
    base_t0_usd = 0.0015

    order = [
        ("cf-llama-3.2-3b", 0),
        ("cf-llama-4-scout-17b", 1),
        ("cf-llama-3.3-70b", 2),
    ]
    catalog: List[ModelSpec] = []
    for alias, tier in order:
        s = raw[alias]
        ratio = s["mean_neurons_per_call"] / base_t0_neurons
        catalog.append(
            ModelSpec(
                name=alias,
                tier=tier,
                model_id=s["model_id"],
                cost_per_1k_input=round(base_t0_usd * ratio, 6),
                cost_per_1k_output=0.0,
                base_latency_sec=float(s["mean_latency_sec"]),
                latency_std_sec=float(max(0.25, s["std_latency_sec"])),
                base_reliability=float(s["overall_pass_pct"]) / 100.0,
                band_pass_rates=(
                    min(0.99, s["easy_pass_pct"] / 100.0),
                    s["medium_pass_pct"] / 100.0,
                    s["hard_pass_pct"] / 100.0,
                ),
            )
        )

    fnrs = {
        "det_math": float(va.get("tier0_det_rule_math", {}).get("fnr", 0.08)),
        "semantic": float(va.get("tier0_self_confidence_semantic", {}).get("fnr", 1.0)),
        "llm_judge": float(va.get("tier0_llm_judge_60", {}).get("fnr", 0.182)),
        "policy": float(va.get("tier0_det_rule_policy", {}).get("fnr", 0.733)),
    }
    return catalog, fnrs


def build_commerce_workflow(
    wf_idx: int,
    rng: np.random.Generator,
    fnrs: Dict[str, float],
    error_penalty_usd: float = 5.0,
    sla_latency_sec: float = 22.0,
) -> WorkflowDAG:
    """
    8-node transactional commerce/dispatch DAG mixing all 3 measured Stage-1 verifiers:
      - DeterministicRuleVerifier (FNR=8.1% math / 0% schema) on lookup, quote, ledger, notify
      - SelfConfidenceVerifier (FNR=100% measured) on noisy Pidgin/code-switched intent parse
      - LLMJudgeVerifier (FNR=18.2% measured live) on high-stakes policy & order commit steps
    """
    hard_case = rng.random() < 0.40
    sem_fnr = fnrs["semantic"]
    judge_fnr = fnrs["llm_judge"]
    det_fnr = min(0.085, fnrs["det_math"])

    nodes = [
        TaskNode(
            "n1_intent",
            "Customer Intent Parse",
            (),
            difficulty=0.60 if hard_case else 0.25,
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.SELF_CONFIDENCE,
            verifier_fnr=sem_fnr,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n2_catalog",
            "Catalog Resolution",
            ("n1_intent",),
            difficulty=0.75 if hard_case else 0.35,
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=det_fnr,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n3_geo",
            "Rider Geo-Match",
            ("n1_intent",),
            difficulty=0.35,
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=0.0,
            error_penalty_usd=error_penalty_usd * 0.5,
        ),
        TaskNode(
            "n4_pricing",
            "Quote Arithmetic",
            ("n2_catalog",),
            difficulty=0.65 if hard_case else 0.45,
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=det_fnr,
            error_penalty_usd=error_penalty_usd,
        ),
        TaskNode(
            "n5_risk",
            "Policy & Cap Audit",
            ("n1_intent",),
            difficulty=0.85 if hard_case else 0.50,
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.LLM_JUDGE,
            verifier_fnr=judge_fnr,
            error_penalty_usd=error_penalty_usd * 1.2,
        ),
        TaskNode(
            "n6_order",
            "Transactional Order Commit",
            ("n3_geo", "n4_pricing", "n5_risk"),
            difficulty=0.85 if hard_case else 0.65,
            input_tokens=1000,
            output_tokens=0,
            has_side_effect=True,
            verifier_type=VerifierType.LLM_JUDGE,
            verifier_fnr=judge_fnr,
            error_penalty_usd=error_penalty_usd * 1.5,
        ),
        TaskNode(
            "n7_ledger",
            "Double-Entry Ledger Split",
            ("n6_order",),
            difficulty=0.60 if hard_case else 0.45,
            input_tokens=1000,
            output_tokens=0,
            has_side_effect=True,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=0.0,
            error_penalty_usd=error_penalty_usd * 1.5,
        ),
        TaskNode(
            "n8_notify",
            "Dispatch Summary",
            ("n6_order",),
            difficulty=0.25,
            input_tokens=1000,
            output_tokens=0,
            verifier_type=VerifierType.DETERMINISTIC,
            verifier_fnr=0.0,
            error_penalty_usd=error_penalty_usd * 0.25,
        ),
    ]
    return WorkflowDAG.from_nodes(
        workflow_id=f"wf_{wf_idx:04d}",
        nodes=nodes,
        sla_latency_sec=sla_latency_sec,
        cost_budget_usd=0.055,
    )


def _next_tier(curr: ModelSpec, catalog: List[ModelSpec]) -> ModelSpec | None:
    for m in catalog:
        if m.tier > curr.tier:
            return m
    return None


def simulate_batch(
    n_workflows: int,
    strategy: str,
    arrival_rate_per_min: float,
    catalog: List[ModelSpec],
    fnrs: Dict[str, float],
    seed: int = 42,
    num_operators: int = 3,
    error_penalty_usd: float = 5.0,
    sla_latency_sec: float = 22.0,
    latency_penalty_per_sec: float = 0.006,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    # NO difficulty oracle for OR-ACP: routes purely from observable DAG slack + verifier FNR!
    router = SlackAwareRouter(
        catalog,
        default_error_penalty_usd=error_penalty_usd,
        use_difficulty_prior=False,
    )
    mdp = MDPEscalationPolicy(
        catalog,
        max_ai_attempts=3,
        latency_penalty_per_sec=latency_penalty_per_sec,
        base_risk_penalty_usd=error_penalty_usd,
        side_effect_risk_penalty_usd=error_penalty_usd * 1.5,
    )
    hq = HumanOperatorQueue(
        num_operators=num_operators,
        mean_service_time_sec=45.0,
        human_hourly_cost_usd=18.0,
        human_reliability=0.98,
    )

    arrivals = np.cumsum(rng.exponential(60.0 / arrival_rate_per_min, size=n_workflows))
    lats: List[float] = []
    llm_costs: List[float] = []
    op_costs: List[float] = []
    sla_viols = 0
    budg_viols = 0
    hitl_total = 0
    silent_errors = 0
    risky_to_human = 0
    risky_to_ai = 0

    for i in range(n_workflows):
        dag = build_commerce_workflow(i, rng, fnrs, error_penalty_usd=error_penalty_usd, sla_latency_sec=sla_latency_sec)
        arr = float(arrivals[i])

        if strategy == "Direct_T0":
            assignments = {nid: catalog[0] for nid in dag.nodes}
        elif strategy == "Direct_T1":
            assignments = {nid: catalog[1] for nid in dag.nodes}
        elif strategy == "Direct_T2":
            assignments = {nid: catalog[2] for nid in dag.nodes}
        elif strategy == "FrugalGPT_AlwaysT0":
            assignments = {nid: catalog[0] for nid in dag.nodes}
        elif strategy == "StaticHITL":
            assignments = {nid: catalog[1] if node.verifier_fnr > 0 else catalog[0] for nid, node in dag.nodes.items()}
        elif strategy in ("Ablation_VerifCPM", "OR_ACP_Full"):
            dec = router.route(dag)
            assignments = dec.assignments
        else:
            raise ValueError(strategy)

        sched = compute_cpm_schedule(dag, {nid: assignments[nid].base_latency_sec for nid in dag.nodes})
        finish_off: Dict[str, float] = {}
        wf_llm = 0.0
        wf_op = 0.0

        for nid in sched.topological_order:
            node = dag.nodes[nid]
            start_off = max((finish_off[d] for d in node.dependencies), default=0.0)
            curr_m = assignments[nid]
            step_lat = 0.0
            attempts = 0

            # 3% irreducible human dispute rate on side-effect order commits
            irreducible = node.has_side_effect and (rng.random() < 0.03)

            while attempts < 3:
                attempts += 1
                step_lat += float(max(0.4, rng.normal(curr_m.base_latency_sec, curr_m.latency_std_sec)))
                c = curr_m.expected_cost(node.input_tokens, node.output_tokens)
                wf_llm += c
                wf_op += c

                p_ok = 0.0 if irreducible else curr_m.success_probability(node.difficulty)
                if rng.random() < p_ok:
                    break

                # Direct non-cascading strategies do not verify/escalate
                if strategy in ("Direct_T0", "Direct_T1", "Direct_T2"):
                    silent_errors += 1
                    break

                # Non-oracle verification: if verifier misses the failure -> silent error!
                if (not irreducible) and node.verifier_fnr > 0.0 and rng.random() < node.verifier_fnr:
                    silent_errors += 1
                    break

                # Caught failure -> apply escalation policy
                now_abs = arr + start_off + step_lat
                nxt = _next_tier(curr_m, catalog)

                if strategy == "StaticHITL":
                    if node.has_side_effect and node.verifier_fnr > 0:
                        risky_to_human += 1
                    svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                    step_lat += hq.enqueue(now_abs, svc)
                    wf_op += hq.direct_ticket_cost_usd()
                    hitl_total += 1
                    if rng.random() >= hq.human_reliability:
                        silent_errors += 1
                    break

                elif strategy in ("FrugalGPT_AlwaysT0", "Ablation_VerifCPM"):
                    if nxt is not None:
                        if node.has_side_effect and node.verifier_fnr > 0:
                            risky_to_ai += 1
                        curr_m = nxt
                    else:
                        if node.has_side_effect and node.verifier_fnr > 0:
                            risky_to_human += 1
                        svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                        step_lat += hq.enqueue(now_abs, svc)
                        wf_op += hq.direct_ticket_cost_usd()
                        hitl_total += 1
                        if rng.random() >= hq.human_reliability:
                            silent_errors += 1
                        break

                elif strategy == "OR_ACP_Full":
                    rem_b = max(0.0, dag.cost_budget_usd - wf_llm)
                    edec = mdp.decide(node, curr_m, attempts, now_abs, hq, rem_b)
                    if edec.action == EscalationAction.ESCALATE_MODEL and nxt is not None:
                        if node.has_side_effect and node.verifier_fnr > 0:
                            risky_to_ai += 1
                        curr_m = nxt
                    elif edec.action == EscalationAction.RETRY_SAME and attempts < 3:
                        if node.has_side_effect and node.verifier_fnr > 0:
                            risky_to_ai += 1
                    else:
                        if node.has_side_effect and node.verifier_fnr > 0:
                            risky_to_human += 1
                        svc = float(max(12.0, rng.exponential(hq.mean_service_time_sec)))
                        step_lat += hq.enqueue(now_abs, svc)
                        wf_op += hq.direct_ticket_cost_usd()
                        hitl_total += 1
                        if rng.random() >= hq.human_reliability:
                            silent_errors += 1
                        break

            finish_off[nid] = start_off + step_lat

        wf_lat = max(finish_off.values())
        lats.append(wf_lat)
        llm_costs.append(wf_llm)
        op_costs.append(wf_op)
        if wf_lat > dag.sla_latency_sec:
            sla_viols += 1
        if wf_llm > dag.cost_budget_usd:
            budg_viols += 1

    assert hq.peak_backlog <= hq.total_escalations
    tot_op = float(np.sum(op_costs))
    # Aligned generalized cost: LLM + human wages + silent-error risk + excess latency past SLA
    excess_lat_cost = sum(max(0.0, t - sla_latency_sec) * latency_penalty_per_sec for t in lats)
    gen_cost = tot_op + silent_errors * error_penalty_usd + excess_lat_cost
    risky_tot = risky_to_human + risky_to_ai

    return {
        "n_workflows": n_workflows,
        "llm_cost_usd": round(float(np.sum(llm_costs)), 2),
        "total_op_cost_usd": round(tot_op, 2),
        "silent_errors": silent_errors,
        "generalized_cost_usd": round(gen_cost, 2),
        "p50_latency_sec": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_sec": round(float(np.percentile(lats, 95)), 2),
        "sla_violation_pct": round(100.0 * sla_viols / n_workflows, 1),
        "budget_violation_pct": round(100.0 * budg_viols / n_workflows, 1),
        "human_handoffs": hitl_total,
        "peak_human_backlog": int(hq.peak_backlog),
        "risky_to_human_pct": round(100.0 * risky_to_human / risky_tot, 1) if risky_tot > 0 else 0.0,
        "risky_to_ai_pct": round(100.0 * risky_to_ai / risky_tot, 1) if risky_tot > 0 else 0.0,
    }


def plot_main_comparison(main_res: Dict[str, Dict[str, float]], out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), dpi=220)

    order = [
        ("Direct_T1", "Direct\nT1 (17B)", "#f59e0b"),
        ("Direct_T2", "Direct\nT2 (70B)", "#64748b"),
        ("StaticHITL", "Static\nHITL", "#dc2626"),
        ("FrugalGPT_AlwaysT0", "Frugal\n(T0)", "#0284c7"),
        ("Ablation_VerifCPM", "Ablation\n(CPM)", "#7c3aed"),
        ("OR_ACP_Full", "OR-ACP\n(Ours)", "#059669"),
    ]
    labels = [lbl for _, lbl, _ in order]
    colors = [col for _, _, col in order]
    x = np.arange(len(order))

    # Panel 1: Silent Errors (lower is better)
    errs = [main_res[k]["silent_errors"] for k, _, _ in order]
    axes[0].bar(x, errs, width=0.58, color=colors)
    for i, v in enumerate(errs):
        axes[0].text(i, v + max(errs) * 0.02, str(v), ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[0].set_title("A. Silent Errors (Non-Oracle, 1k Wfs)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.0)
    axes[0].set_ylabel("Silent Errors (count)")
    axes[0].set_ylim(0, max(errs) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: p95 Latency (log scale)
    p95s = [main_res[k]["p95_latency_sec"] for k, _, _ in order]
    axes[1].bar(x, p95s, width=0.58, color=colors)
    axes[1].set_yscale("log")
    for i, v in enumerate(p95s):
        axes[1].text(i, v * 1.14, f"{v:.0f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_title("B. Tail Latency p95 (Log Scale, SLA=22s)", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.0)
    axes[1].set_ylabel("p95 Wall-Clock Latency (s)")
    axes[1].set_ylim(10, max(p95s) * 2.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Generalized Total Cost (Ops + Silent-Error Penalty + Excess Latency, log scale)
    gens = [main_res[k]["generalized_cost_usd"] for k, _, _ in order]
    axes[2].bar(x, gens, width=0.58, color=colors)
    axes[2].set_yscale("log")
    for i, v in enumerate(gens):
        axes[2].text(i, v * 1.15, f"${v:,.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[2].set_title("C. Total Generalized Cost (Log Scale)", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.0)
    axes[2].set_ylabel("1,000-Workflow Generalized Cost (USD)")
    axes[2].set_ylim(1000, max(gens) * 2.8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Live-Calibrated 1,000-Workflow Stress Test (16 wf/min, 3 Operators, SLA=22s, Non-Oracle Verification)",
        fontweight="bold",
        fontsize=10.8,
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "fig1_main_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_regime_phase_map(
    grid_data: Dict[str, object],
    burst_crossover: List[Dict[str, float]],
    out_dir: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})

    rates = grid_data["rates"]
    penalties = grid_data["penalties"]
    winners = grid_data["winner_idx"]  # shape (len(penalties), len(rates))
    savings = grid_data["saving_pct"]

    # 0=FrugalGPT, 1=Direct_T1, 2=StaticHITL, 3=OR_ACP
    cmap = ListedColormap(["#bae6fd", "#fde68a", "#fecaca", "#a7f3d0"])
    short_names = ["Frugal", "Direct T1", "HITL", "OR-ACP"]
    txt_colors = ["#0369a1", "#92400e", "#991b1b", "#065f46"]

    axes[0].imshow(winners, cmap=cmap, vmin=0, vmax=3, aspect="auto", origin="lower")
    for r_i in range(len(penalties)):
        for c_i in range(len(rates)):
            w = int(winners[r_i][c_i])
            sv = float(savings[r_i][c_i])
            axes[0].text(
                c_i,
                r_i,
                f"{short_names[w]}\n(-{sv:.0f}%)",
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color=txt_colors[w],
            )
    axes[0].set_xticks(range(len(rates)))
    axes[0].set_xticklabels([f"{int(r)}" for r in rates])
    axes[0].set_yticks(range(len(penalties)))
    axes[0].set_yticklabels([f"${p:g}" for p in penalties])
    axes[0].set_xlabel("Workflow Arrival Rate λ (workflows / min, 3 operators)")
    axes[0].set_ylabel("Silent-Error Cost Penalty Λ (USD / error)")
    axes[0].set_title("A. Operating-Regime Phase Map (Lowest Generalized Cost)", fontweight="bold")

    # Panel B: Dynamic Queue-Aware Escalation Crossover (High-Stakes Lambda=$25)
    bx = [pt["arrival_rate_per_min"] for pt in burst_crossover]
    hum_pct = [pt["risky_to_human_pct"] for pt in burst_crossover]
    ai_pct = [pt["risky_to_ai_pct"] for pt in burst_crossover]
    axes[1].plot(bx, hum_pct, marker="o", color="#dc2626", linewidth=2.2, label="Routed to Human Review (%)")
    axes[1].plot(bx, ai_pct, marker="D", color="#059669", linewidth=2.2, label="Routed to AI Tier Escalation (%)")
    axes[1].set_title("B. Queue-Aware Switching Crossover (Λ = $25)", fontweight="bold")
    axes[1].set_xlabel("Workflow Arrival Rate λ (workflows / min)")
    axes[1].set_ylabel("Share of High-Risk Caught Failures (%)")
    axes[1].set_ylim(-5, 108)
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.3, loc="center right")

    fig.suptitle(
        "Operating-Regime Characterization & Queue-Aware Escalation Behavior (Empirical Cloudflare Calibration)",
        fontweight="bold",
        fontsize=10.8,
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "fig2_burst_congestion.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not LIVE_CF_PATH.exists():
        raise FileNotFoundError(f"Run live_eval_cloudflare.py first to produce {LIVE_CF_PATH}")

    catalog, fnrs = load_calibrated_catalog()
    print("Loaded v3 empirical Cloudflare catalog & FNRs:", fnrs)

    strategies = [
        "Direct_T0",
        "Direct_T1",
        "Direct_T2",
        "StaticHITL",
        "FrugalGPT_AlwaysT0",
        "Ablation_VerifCPM",
        "OR_ACP_Full",
    ]

    print("\n=== STAGE 4: LIVE-CALIBRATED 1,000-WORKFLOW STRESS TEST (16 wf/min, SLA=22s, Λ=$5) ===")
    main_res: Dict[str, Dict[str, float]] = {}
    for s in strategies:
        # Common Random Numbers (CRN): identical seed across policies removes simulation noise
        res = simulate_batch(
            n_workflows=1000,
            strategy=s,
            arrival_rate_per_min=16.0,
            catalog=catalog,
            fnrs=fnrs,
            seed=2026,
            error_penalty_usd=5.0,
            sla_latency_sec=22.0,
        )
        main_res[s] = res
        print(
            f"  {s:<20} LLM=${res['llm_cost_usd']:>5.2f} | Ops=${res['total_op_cost_usd']:>6.2f} | "
            f"Silent={res['silent_errors']:>4d} | Gen=${res['generalized_cost_usd']:>7.1f} | "
            f"p50={res['p50_latency_sec']:>5.1f}s | p95={res['p95_latency_sec']:>7.1f}s | "
            f"SLAViol={res['sla_violation_pct']:>5.1f}% | HITL={res['human_handoffs']:>3d} | PeakQ={res['peak_human_backlog']:>3d}"
        )

    # 2D Operating-Regime Phase Map: arrival rate x silent-error penalty
    rates = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0]
    penalties = [0.05, 0.25, 1.00, 5.00, 15.00, 25.00]
    regime_policies = ["FrugalGPT_AlwaysT0", "Direct_T1", "StaticHITL", "OR_ACP_Full"]

    winner_idx: List[List[int]] = []
    saving_pct: List[List[float]] = []
    regime_cells: List[Dict[str, object]] = []

    print("\n=== 2D OPERATING-REGIME PHASE MAP (Arrival Rate x Silent-Error Penalty) ===")
    for p_val in penalties:
        row_w: List[int] = []
        row_s: List[float] = []
        for r_val in rates:
            costs = {}
            for pol in regime_policies:
                sim = simulate_batch(
                    n_workflows=500,
                    strategy=pol,
                    arrival_rate_per_min=r_val,
                    catalog=catalog,
                    fnrs=fnrs,
                    seed=9000 + int(r_val * 10) + int(p_val * 100),
                    error_penalty_usd=p_val,
                    sla_latency_sec=22.0,
                )
                costs[pol] = sim["generalized_cost_usd"]
            ordered = sorted(costs.items(), key=lambda kv: kv[1])
            best_pol, best_c = ordered[0]
            second_c = ordered[1][1]
            sv = 100.0 * (second_c - best_c) / max(1e-6, second_c)
            row_w.append(regime_policies.index(best_pol))
            row_s.append(round(sv, 1))
            regime_cells.append(
                {
                    "arrival_rate": r_val,
                    "error_penalty_usd": p_val,
                    "winner": best_pol,
                    "saving_vs_runner_up_pct": round(sv, 1),
                    "costs": costs,
                }
            )
        winner_idx.append(row_w)
        saving_pct.append(row_s)
        print(f"  Lambda=${p_val:>5.2f} -> {[regime_policies[w][:6] for w in row_w]}")

    # High-stakes dynamic escalation crossover sweep (Lambda = $25)
    burst_crossover: List[Dict[str, float]] = []
    for r_val in rates:
        sim_hi = simulate_batch(
            n_workflows=500,
            strategy="OR_ACP_Full",
            arrival_rate_per_min=r_val,
            catalog=catalog,
            fnrs=fnrs,
            seed=4400 + int(r_val),
            error_penalty_usd=25.0,
            sla_latency_sec=22.0,
        )
        sim_hi["arrival_rate_per_min"] = r_val
        burst_crossover.append(sim_hi)

    results_dir = ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    grid_data = {
        "rates": rates,
        "penalties": penalties,
        "policies": regime_policies,
        "winner_idx": winner_idx,
        "saving_pct": saving_pct,
        "cells": regime_cells,
    }
    out = {
        "calibration_fnrs": fnrs,
        "sla_latency_sec": 22.0,
        "main_1000wf": main_res,
        "regime_phase_map": grid_data,
        "burst_crossover_25": burst_crossover,
    }
    (results_dir / "benchmark_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_main_comparison(main_res, results_dir)
    plot_regime_phase_map(grid_data, burst_crossover, results_dir)
    print(f"\nSaved v3 stress-test, regime map & figures to {results_dir}")


if __name__ == "__main__":
    main()
