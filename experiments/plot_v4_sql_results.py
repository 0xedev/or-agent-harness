"""Generate Figure 5: Cross-Family & Cross-Provider Live Text-to-SQL + Dispatch DAGs (n=165) & Online Calibration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def _plot_ladder_panel(ax, data: dict, title: str) -> None:
    s = data["summary"]
    order = [
        ("FrugalGPT_SelfConf", "Frugal\nSelfConf", "#94a3b8"),
        ("FrugalGPT_SameVerif", "Frugal\nSameVer", "#0284c7"),
        ("Direct_T1_SameVerif", "Direct T1\nSameVer", "#f59e0b"),
        ("Direct_T2_SameVerif", "Direct T2\nSameVer", "#475569"),
        ("OR_ACP_Online", "OR-ACP\n100% Aud", "#059669"),
        ("OR_ACP_Online_15pct", "OR-ACP\n15% Aud", "#10b981"),
    ]
    x = np.arange(len(order))
    acc = [s[k]["e2e_success_pct"] for k, _, _ in order]
    lo = [max(0.0, s[k]["e2e_success_pct"] - s[k]["e2e_ci95"][0]) for k, _, _ in order]
    hi = [max(0.0, s[k]["e2e_ci95"][1] - s[k]["e2e_success_pct"]) for k, _, _ in order]

    ax.bar(
        x,
        acc,
        width=0.60,
        color=[c for _, _, c in order],
        yerr=[lo, hi],
        capsize=2.4,
        error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
    )
    for i, (k, _, _) in enumerate(order):
        val = s[k]["e2e_success_pct"]
        se = s[k]["silent_errors"]
        y_txt = min(105, val + hi[i] + 2.0)
        ax.text(
            i,
            y_txt,
            f"{val:.0f}%\n({se} SE)",
            ha="center",
            va="bottom",
            fontsize=6.7,
            fontweight="bold",
        )
    ax.set_title(title, fontweight="bold", fontsize=9.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=6.9)
    ax.set_ylabel("E2E Success (%) ± 95% Wilson CI")
    ax.set_ylim(0, 125)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def main() -> None:
    cf1 = json.loads((RESULTS / "live_sql_dag_cloudflare_v4.json").read_text(encoding="utf-8"))
    cf2_path = RESULTS / "live_sql_dag_cloudflare_mistral_v4.json"
    gq_path = RESULTS / "live_sql_dag_groq_v4.json"
    cf2 = json.loads(cf2_path.read_text(encoding="utf-8")) if cf2_path.exists() else None
    gq = json.loads(gq_path.read_text(encoding="utf-8")) if gq_path.exists() else None

    plt.rcParams.update({"font.size": 8.9, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=220)

    _plot_ladder_panel(
        axes[0],
        cf1,
        f"A. CF REST (n={cf1['n_workflows']}: Llama3B/Qwen32B/DS-V4.1)",
    )
    if cf2 is not None:
        _plot_ladder_panel(
            axes[1],
            cf2,
            f"B. CF REST (n={cf2['n_workflows']}: Mistral7B/24B/DS-V4.1)",
        )
    elif gq is not None:
        _plot_ladder_panel(
            axes[1],
            gq,
            f"B. Groq LPU (n={gq['n_workflows']}: Allam7B/Qwen27B/GPT-OSS-120B)",
        )

    # Panel C: Online Beta-Binomial Calibration (100% vs 15% Sampled Audit)
    for data, lbl_p, col_e2e, col_15, col_fnr, mk in [
        (cf1, "CF Llama/DS (n=100)", "#059669", "#34d399", "#dc2626", "o"),
        (cf2, "CF Mistral/DS (n=50)", "#0284c7", "#38bdf8", "#f97316", "^"),
    ]:
        if data is None:
            continue
        curve = data.get("online_learning_curve", [])
        curve15 = data.get("online_learning_curve_15pct", [])
        if curve:
            xs = [pt["workflow_idx"] for pt in curve]
            e2es = [pt["cum_e2e_pct"] for pt in curve]
            fnrs = [pt["tracker"]["verifier_fnr"]["self_confidence"]["ucb"] * 100.0 for pt in curve]
            axes[2].plot(xs, e2es, marker=mk, color=col_e2e, linewidth=2.0, label=f"{lbl_p}: 100% Aud E2E")
            axes[2].plot(xs, fnrs, marker=mk, linestyle="--", color=col_fnr, linewidth=1.4, label=f"{lbl_p}: SelfConf FNR")
        if curve15:
            xs15 = [pt["workflow_idx"] for pt in curve15]
            e2es15 = [pt["cum_e2e_pct"] for pt in curve15]
            axes[2].plot(xs15, e2es15, marker=mk, linestyle=":", color=col_15, linewidth=2.0, label=f"{lbl_p}: 15% Aud E2E")

    axes[2].set_title("C. Online Calibration: 100% vs. 15% Audit", fontweight="bold", fontsize=9.0)
    axes[2].set_xlabel("Live Workflows Processed")
    axes[2].set_ylabel("Cumulative Rate (%)")
    axes[2].set_ylim(0, 112)
    axes[2].grid(linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=6.5, loc="lower right")

    tot_n = cf1["n_workflows"] + (cf2["n_workflows"] if cf2 else 0) + (gq["n_workflows"] if gq else 0)
    fig.suptitle(
        f"v4 Live Text-to-SQL (SQLite) + Multi-Constraint Dispatch DAGs Across 5 Model Families (Total n={tot_n} Live Workflows)",
        fontweight="bold",
        fontsize=10.5,
        y=0.99,
    )
    plt.tight_layout()
    out_p = RESULTS / "fig5_v4_cross_provider_sql.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
