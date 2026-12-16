"""Generate Figure 4: Live 150-Task Calibration, Non-Oracle Verifiers, and 20 Live 4-Step DAGs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def main() -> None:
    eval_data = json.loads((RESULTS / "live_cloudflare_eval_v3.json").read_text(encoding="utf-8"))
    dag_data = json.loads((RESULTS / "live_dag_eval_v3.json").read_text(encoding="utf-8"))

    summary = eval_data["summary"]
    va = eval_data["verifier_analysis"]
    dag_sum = dag_data["summary"]

    plt.rcParams.update({"font.size": 9.0, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=220)

    # Panel A: 150-Task Accuracy by Difficulty with 95% Wilson CI Error Bars
    tiers = [
        ("cf-llama-3.2-3b", "T0: Llama-3.2-3B", "#0284c7"),
        ("cf-llama-4-scout-17b", "T1: Scout-17B", "#f59e0b"),
        ("cf-llama-3.3-70b", "T2: Llama-3.3-70B", "#059669"),
    ]
    bands = [("easy", "Easy\n(n=50)"), ("medium", "Medium\n(n=50)"), ("hard", "Hard\n(n=50)"), ("overall", "Overall\n(n=150)")]
    x = np.arange(len(bands))
    w = 0.25
    for idx, (alias, lbl, col) in enumerate(tiers):
        s = summary[alias]
        means, lo_err, hi_err = [], [], []
        for bkey, _ in bands:
            m = s[f"{bkey}_pass_pct"]
            ci_lo, ci_hi = s[f"{bkey}_ci95"]
            means.append(m)
            lo_err.append(max(0.0, m - ci_lo))
            hi_err.append(max(0.0, ci_hi - m))
        axes[0].bar(
            x + (idx - 1) * w,
            means,
            width=w,
            color=col,
            label=lbl,
            yerr=[lo_err, hi_err],
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
        )
    axes[0].set_title("A. Live Accuracy ± 95% Wilson CI (450 Calls)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([b[1] for b in bands], fontsize=8.1)
    axes[0].set_ylabel("Exact Task Accuracy (%)")
    axes[0].set_ylim(0, 112)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.6, loc="lower left")

    # Panel B: Non-Oracle Verifier False-Negative Rate (Silent Error Leakage) on Tier 0
    v_items = [
        ("Self-Conf\n(Semantic)", va["tier0_self_confidence_semantic"]["fnr"] * 100.0, "#dc2626"),
        ("Self-Conf\n(All 150)", va["tier0_self_confidence_all"]["fnr"] * 100.0, "#ef4444"),
        ("Det. Rules\n(Semantic)", va["tier0_det_rule_semantic"]["fnr"] * 100.0, "#f97316"),
        ("LLM Judge\n(17B, n=60)", va["tier0_llm_judge_60"]["fnr"] * 100.0, "#0284c7"),
        ("Det. Rules\n(Math)", va["tier0_det_rule_math"]["fnr"] * 100.0, "#059669"),
    ]
    vx = np.arange(len(v_items))
    v_vals = [v[1] for v in v_items]
    axes[1].bar(vx, v_vals, width=0.58, color=[v[2] for v in v_items])
    for i, val in enumerate(v_vals):
        axes[1].text(i, val + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[1].set_title("B. Tier-0 Verifier FNR (Missed Wrong Answers)", fontweight="bold")
    axes[1].set_xticks(vx)
    axes[1].set_xticklabels([v[0] for v in v_items], fontsize=7.6)
    axes[1].set_ylabel("False-Negative Rate FNR (%) — Lower Better")
    axes[1].set_ylim(0, max(108, max(v_vals) + 15))
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Live 20 End-to-End 4-Step Commerce DAGs (apples-to-apples SameVerif baselines)
    d_order = [
        ("FrugalGPT_SelfConf", "Frugal\nSelfConf", "#94a3b8"),
        ("FrugalGPT_SameVerif", "Frugal\nSameVer", "#0284c7"),
        ("Direct_T1_SameVerif", "Direct T1\nSameVer", "#f59e0b"),
        ("Direct_T2_SameVerif", "Direct T2\nSameVer", "#475569"),
        ("OR_ACP", "OR-ACP\n(Ours)", "#059669"),
    ]
    dx = np.arange(len(d_order))
    d_acc = [dag_sum[k]["e2e_success_pct"] for k, _, _ in d_order]
    d_lo = [max(0.0, dag_sum[k]["e2e_success_pct"] - dag_sum[k]["e2e_ci95"][0]) for k, _, _ in d_order]
    d_hi = [max(0.0, dag_sum[k]["e2e_ci95"][1] - dag_sum[k]["e2e_success_pct"]) for k, _, _ in d_order]
    axes[2].bar(
        dx,
        d_acc,
        width=0.58,
        color=[c for _, _, c in d_order],
        yerr=[d_lo, d_hi],
        capsize=2.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
    )
    for i, (k, _, _) in enumerate(d_order):
        val = dag_sum[k]["e2e_success_pct"]
        se = dag_sum[k]["silent_errors"]
        axes[2].text(i, min(105, val + d_hi[i] + 2.0), f"{val:.0f}%\n({se} SE)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[2].set_title("C. Live 4-Step Commerce DAGs (n=20, Non-Oracle)", fontweight="bold")
    axes[2].set_xticks(dx)
    axes[2].set_xticklabels([lbl for _, lbl, _ in d_order], fontsize=7.6)
    axes[2].set_ylabel("End-to-End Workflow Success (%)")
    axes[2].set_ylim(0, 122)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Live Cloudflare Workers AI Experiments: Calibration, Verifier Leakage, and End-to-End Multi-Step DAGs",
        fontweight="bold",
        fontsize=10.8,
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(RESULTS / "fig4_live_cloudflare_tiers.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {RESULTS / 'fig4_live_cloudflare_tiers.png'}")


if __name__ == "__main__":
    main()
