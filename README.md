# OR-ACP (`or-agent-harness`): Verification- and Slack-Aware Routing for Multi-Agent Workflows

A lightweight, zero-dependency Python library for routing and escalating multi-step LLM workflow DAGs under **imperfect runtime verification**, **online Beta-Binomial calibration**, and **finite human-operator queues**, with tested **`CloudflareWorkersAIAdapter`**, **`OpenAICompatibleAdapter`** (Groq/OpenRouter/DeepSeek/vLLM), and **`LiteLLMAdapter`** integrations.

- **Preprint PDF (v4, Zenodo DOI):** [`paper/OR_Agent_Control_Plane.pdf`](paper/OR_Agent_Control_Plane.pdf) &middot; DOI: [`10.5281/zenodo.25301290`](https://doi.org/10.5281/zenodo.25301290)
- **Core Library:** `src/or_harness/` (`dag.py`, `router.py`, `verifiers.py`, `calibration.py`, `escalation.py`, `executor.py`, `envelope.py`)
- **Provider Adapters:** `src/or_harness/adapters/` (`cloudflare.py`, `openai_compat.py`, `litellm_adapter.py`)
- **Tests:** `18/18` passing (`python -m unittest discover -s tests -v`)

## Core Finding: Small-Model Overconfidence Breaks Naive Cascading

Across **2,100+ live calls** spanning two cloud providers (**Cloudflare Workers AI REST** and **Groq LPU**) and five model families (**Meta Llama**, **Alibaba Qwen**, **Mistral**, **DeepSeek**, and **OpenAI GPT-OSS**):

- **`llama-3.2-3b` reports confidence &ge; 0.80 on 96.7% of its wrong answers** (`ECE = 0.396`; `100.0%` false-negative rate on Nigerian Pidgin / code-switched intents), whereas deterministic checks catch `91.9%` of math errors at `0ms` and a live `17B` judge catches `81.8%` at a `+5.01s` latency tax.
- **Even live SQLite execution has non-zero semantic FNR on weak models:** on Groq, `allam-2-7b` wrote syntactically valid SQLite `SELECT JOIN` queries that silently dropped `WHERE v.kyc_verified = 1`, returning unverified trap vendors (`0.0%` E2E).
- **Online Beta-Binomial Calibration (`OR-ACP Online`, Survivorship-Bias-Free + 15% Sampled Audit):** Starting completely cold without offline lookup tables—and recording rejected intermediate attempts `tiers_tried[:-1]` at zero audit cost—`OnlineReliabilityTracker` achieves **98.7% pooled E2E success** (`[95.3, 99.6]`, `2` silent errors total, both during initial warmup; **identical `98.7%` under 15% sampled human audits**) across **150 zero-error Cloudflare live Text-to-SQL + Multi-Constraint Dispatch DAGs**, beating apples-to-apples `FrugalGPT_SameVerif` (`73.3%`, `[65.7, 79.8]`, `40` silent errors — 20x higher) by **+25.4 pts** and `FrugalGPT_SelfConf` (`11.3%`, `133` silent errors) by **+87.4 pts**. On Ladder B (`Mistral-7B -> Mistral-24B -> DeepSeek-V4.1`), OR-ACP cuts live LLM spend by **-23.5%** vs. Direct Frontier (`-28.0%` to `-28.9%` under `$3/$15`–`$10/$30` frontier API pricing).

## Experimental Summary (v4)

### 1. Stage 1 — Live Cloudflare Calibration & Verifier Leakage (150 Tasks &times; 3 Tiers = 450 Calls + 60 Judge Calls, 0 API Errors)
| Model Tier | Overall [95% CI] | Easy (50) | Med (50) | Hard (50) | Mean Lat | Neurons | Conf (Wrong) | ECE | Overconf@0.8 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cf-llama-3.2-3b` (T0) | 60.0% [52.0, 67.5] | 100.0% | 34.0% | 46.0% | **1.41s** | **292 (1.0x)** | 0.944 | 0.396 | **96.7%** |
| `cf-llama-4-scout-17b` (T1) | 70.7% [62.9, 77.4] | 100.0% | **46.0%** | 66.0% | 3.24s | 1,047 (3.6x) | 0.859 | 0.248 | 86.4% |
| `cf-llama-3.3-70b-fp8` (T2) | **73.3% [65.7, 79.8]** | 100.0% | **46.0%** | **74.0%** | 2.15s | 1,924 (6.6x) | **0.348** | **0.053** | **35.0%** |

### 2. Stage 2 — Live 4-Step Text-to-SQL (SQLite) + Multi-Constraint Dispatch DAGs (n=165 Across 2 Providers & 5 Families)
| Ladder & Strategy (SameVerif Controls) | E2E Success [95% CI] | Silent Err | HITL | Mean Lat | p95 Lat | LLM Cost (USD) | Calls |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ladder A — Cloudflare REST (n=100, 0 API errors: Llama3B / Qwen32B / DeepSeek-V4.1)** | | | | | | | |
| `FrugalGPT_SelfConf` | 0.0% [0.0, 3.7] | 100 | 0 | **2.09s** | **3.40s** | **0.0192** | 413 |
| `FrugalGPT_SameVerif` | 68.0% [58.3, 76.3] | 32 | 0 | 5.22s | 6.20s | 0.1250 | 685 |
| `Direct_T1_SameVerif` (Qwen2.5-Coder-32B) | 54.0% [44.3, 63.4] | 2 | 86 | 5.71s | 6.31s | 0.1429 | 400 |
| `Direct_T2_SameVerif` (DeepSeek-V4.1-Flash) | **99.0% [94.6, 99.8]** | **0** | 1 | 5.14s | 8.20s | 0.1122 | 400 |
| **OR-ACP Online (100% / 15% Sampled Audit)** | **100.0% [96.3, 100.0]** | **0** | **0** | 5.19s | 8.20s | 0.1140 | 417 |
| **Ladder B — Cloudflare REST (n=50, 0 API errors: Mistral7B / Mistral24B / DeepSeek-V4.1)** | | | | | | | |
| `FrugalGPT_SelfConf` | 34.0% [22.4, 47.8] | 33 | 0 | 17.98s | 23.32s | **0.0253** | 329 |
| `FrugalGPT_SameVerif` | 84.0% [71.5, 91.7] | 8 | 0 | 17.45s | 19.63s | 0.0426 | 387 |
| `Direct_T1_SameVerif` (Mistral-Small-24B) | 50.0% [36.6, 63.4] | 1 | 47 | **4.98s** | **7.31s** | 0.0396 | 200 |
| `Direct_T2_SameVerif` (DeepSeek-V4.1-Flash) | **98.0% [89.5, 99.6]** | **0** | 1 | 5.14s | 7.69s | 0.0570 | 200 |
| **OR-ACP Online (100% Audit, -23.5% Live / -28.0% @ $3/$15)** | **96.0% [86.5, 98.9]** | **2** | **0** | 12.31s | 16.53s | **0.0436** | 222 |
| **OR-ACP Online (15% Sampled Audit, 7/50 audited)** | **96.0% [86.5, 98.9]** | **2** | **0** | 6.71s | 14.65s | 0.0536 | 211 |
| **Ladder C — Groq LPU (n=15, 100-RPD free tier: Allam7B / Qwen3.8-27B / OpenAI GPT-OSS-120B)** | | | | | | | |
| `FrugalGPT_SelfConf` / `SameVerif` (Allam-7B) | 0.0% [0.0, 20.4] | 15 | 0 | 1.36 / 1.84s | 1.53 / 3.66s | 0.0022 / 0.0030 | 60 / 65 |
| `Direct_T1_SameVerif` (Qwen3.8-27B) | 46.7% [24.8, 69.9] | 1 | 10 | 2.81s | 4.01s | 0.0080 | 60 |
| `Direct_T2_SameVerif` (GPT-OSS-120B) | **100.0% [79.6, 100.0]** | **0** | 0 | 2.55s | **2.98s** | 0.0095 | 60 |
| **OR-ACP Online (100% / 15% Aud)** *(100% wfs 11-15; prunes T1)* | 66.7% [41.7, 84.8] | 5 | **0** | **2.48s** | 3.27s | **0.0085** | 63 |

### 3. Stage 3 — Non-Oracle `RouterBench` 500-DAG Replay (Realistic FNR = 30%, SLA = 24s, CRN)
| Strategy | Wf. Success | Silent Err | LLM (USD) | Ops (USD) | Gen. Cost (USD) | p95 (s) | HITL | Peak Q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct_T2` (GPT-4, no HITL) | 38.4% | 422 | 12.41 | 12.41 | 856.41 | 17.4 | 0 | 0 |
| `StaticHITL` (No Cascade) | 65.8% | 192 | 0.37 | 330.22 | 714.22 | 11,303.7 | 1,466 | 542 |
| `FrugalGPT` (Always T0) | 39.8% | 408 | **3.51** | **53.46** | 869.46 | 137.4 | 222 | 14 |
| **OR-ACP Full (Ours)** | **91.0%** | **46** | 11.12 | 77.27 | **169.27 (-80.5%)** | 202.8 | 294 | 24 |

### 4. Stage 4 — Live-Calibrated 1,000-Workflow Stress Test (16 wf/min, 3 Operators, SLA = 22s, &Lambda; = USD 5)
| Strategy | LLM (USD) | Ops (USD) | Silent Err | Gen. Cost (USD) | p50 (s) | p95 (s) | SLA Viol. | HITL | Peak Q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct_T1` (17B) / `Direct_T2` (70B) | 43.00 / 79.03 | 43.00 / 79.03 | 2,390 / 2,268 | 11,996 / 11,419 | 18.0 / 11.8 | 25.0 / 16.3 | 18.3% / 0.0% | 0 | 0 |
| `StaticHITL` | 31.37 | 511.30 | **450** | 119,052.4 | 20,037.3 | 37,764.9 | 93.5% | 2,133 | 1,160 |
| `FrugalGPT` (Always T0) | **34.42** | **117.44** | 628 | 5,233.2 | 16.9 | **1,643.2** | 36.1% | 369 | 109 |
| `Ablation` (Verif+CPM Only) | 42.66 | 227.38 | 507 | 22,300.7 | 1,634.1 | 9,761.8 | 62.6% | 821 | 472 |
| **OR-ACP Full (Ours)** | 50.44 | 131.44 | 567 | **4,755.7 (-9.1%)** | **16.5** | 1,817.9 | **34.1%** | **360** | **98** |

## Reproduce Everything
```bash
# 1. Unit tests (18/18: CPM, verifiers, survivorship-free online calibrator & Pareto pruning, queue invariants, adapters)
python -m unittest discover -s tests -v

# 2. Stage 1: Live 150-task Cloudflare calibration + 60 live LLM-Judge calls
python experiments/live_eval_cloudflare.py

# 3. Stage 2 (v4): Live 165-DAG SQLite Text-to-SQL + Multi-Constraint Dispatch across Cloudflare & Groq
python experiments/live_sql_dag_eval.py --provider cloudflare --n 100
python experiments/live_sql_dag_eval.py --provider cloudflare_mistral --n 50
python experiments/live_sql_dag_eval.py --provider groq --n 15
python experiments/plot_v4_sql_results.py

# 4. Stage 3: Non-oracle RouterBench 500-DAG replay (requires routerbench_0shot.pkl)
python experiments/routerbench_dag_eval.py

# 5. Stage 4: Calibrated 1,000-workflow stress test, 2D regime phase map & crossover plot
python experiments/benchmark.py
```

## Scope & Honest Deployment Boundaries
OR-ACP targets **asynchronous, high-volume back-office DAGs** (compliance, claims, batch moderation, analytics) with real multi-second parallel slack and congested human queues. On **live user-facing consumer apps** (sub-second DB queries, live mobile spinner) or **low-stakes tasks** (`error penalty <= USD 0.25`), direct routing to a single fast, well-calibrated MoE frontier model (`DeepSeek-V4.1-Flash`, `GPT-OSS-120B`, or `Llama-3.3-70B-FP8`) beats serial cascading.

## Citation
```bibtex
@misc{adefolalu2026oracp,
  title={Verification- and Slack-Aware Routing for Multi-Agent Workflows: Why Small-Model Overconfidence Breaks Naive Cascading},
  author={Adefolalu, Ayobami Joseph},
  year={2026},
  publisher={Zenodo},
  version={v4.0},
  doi={10.5281/zenodo.25301290},
  url={https://doi.org/10.5281/zenodo.25301290}
}
```

## License
MIT
