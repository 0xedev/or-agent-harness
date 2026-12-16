# OR-ACP: Operations Research as an Agentic Control Plane (`or-agent-harness`)

A lightweight, zero-dependency Python Operations Research decision layer that sits between durable execution engines (**Temporal**, **Restate**) and multi-provider LLM gateways (**LiteLLM**, **Portkey**, **Cloudflare Workers AI**) to jointly optimize multi-agent latency, cost, human-operator congestion, and transactional safety.

- **Paper PDF (5-page IEEE format, audited v2):** [`paper/OR_Agent_Control_Plane.pdf`](paper/OR_Agent_Control_Plane.pdf)
- **Core Library:** `src/or_harness/` (`dag.py`, `router.py`, `escalation.py`, `envelope.py`)
- **Tests:** 7/7 passing (`python -m unittest discover -s tests -v`), including exact queue-backlog invariants and dynamic idle-vs-congested MDP switching.

## Audited Three-Stage Results

### 1. Live Cloudflare Workers AI Evaluation (60 Tasks &times; 3 Tiers = 180 Real Calls, 0 API Errors)
| Model Tier | Overall | Easy (20) | Medium (20) | Hard/Adv (20) | Raw JSON | Mean &plusmn; SD Lat. | Total Neurons |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama-3.2-3b` (Tier 0) | 61.7% | **100.0%** | 40.0% | 45.0% | 100.0% | **1.87 &plusmn; 0.22s** | **93.2 (1.0x)** |
| `llama-4-scout-17b` (Tier 1) | **80.0%** | **100.0%** | **60.0%** | 80.0% | 100.0% | 3.01 &plusmn; 0.62s | 333.6 (3.6x) |
| `llama-3.3-70b` (Tier 2) | **80.0%** | **100.0%** | 55.0% | **85.0%** | 98.3% | 2.72 &plusmn; 1.18s | 591.4 (6.3x) |

### 2. Public `RouterBench` 500-DAG Replay (8 Operators, 98% Human Accuracy, Fair Cascading Baselines)
| Strategy | LLM Cost | Total Cost | Wf. Success | p50 | p95 | HITL | Peak Q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All Economy (`Mistral-7B`, no HITL) | \$0.16 | \$0.16 | 0.0% | 5.6s | 6.6s | 0 | 0 |
| All Frontier (`GPT-4`, no HITL) | \$12.41 | \$12.41 | 38.4% | 15.2s | 17.7s | 0 | 0 |
| Static HITL (No Cascade) | \$8.75 | \$260.07 | 96.0% | 3,282.1s | 6,425.0s | 1,117 | 430 |
| FrugalGPT Cascade (Always T0) | **\$5.25** | **\$69.60** | 99.0% | 22.9s | **167.9s** | **286** | **17** |
| 2026 Cascade (DAG-Blind Baseline) | \$10.76 | \$83.66 | **99.2%** | 23.8s | 210.6s | 324 | 21 |
| **OR-ACP Full (Ours)** | \$10.58 | \$78.76 (-5.9% vs. DB) | 99.0% | **22.1s** | 176.1s (-16.4% vs. DB) | 303 | 18 |

### 3. Live-Calibrated 1,000-Workflow Stress Test (16 wf/min, 2 Operators, 3% Irreducible Disputes)
| Strategy | LLM (USD) | Total (USD) | p50 (s) | p95 (s) | SLA Viol. | Budg. Viol. | HITL | Peak Q | Silent Err | Corrupt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Sequential | \$86.56 | \$151.14 | 26.14 | 2,712.88 | 99.9% | 100.0% | 287 | 120 | 20 | 227 |
| Parallel Frontier | \$86.39 | \$150.52 | 17.72 | 2,078.33 | 84.8% | 100.0% | 285 | 106 | 17 | 0 |
| Static HITL (No Cascade) | \$36.98 | \$195.15 | 1,580.11 | 13,385.00 | 69.3% | 36.2% | 703 | 437 | **15** | 0 |
| FrugalGPT Cascade (Always T0) | **\$26.79** | **\$59.64** | 15.72 | 189.75 | 65.9% | **6.8%** | 146 | 13 | 79 | 0 |
| 2026 Cascade (DAG-Blind) | \$46.97 | \$68.12 | 15.11 | 71.12 | 66.5% | 51.7% | **94** | **5** | 19 | 0 |
| Ablation: CPM Slack Only | \$42.74 | \$67.49 | **15.07** | 58.61 | **65.1%** | 38.9% | 110 | **5** | 17 | 0 |
| **OR-ACP Full (Ours)** | \$43.26 | \$65.98 | 15.16 | **47.75 (-32.9%)** | 68.0% | 38.6% | 101 | **5** | 25 | **0** |

## Reproduce Everything
```bash
# 1. Unit tests (7/7)
python -m unittest discover -s tests -v

# 2. Live 60-task Cloudflare Workers AI eval (requires authenticated `cf` CLI)
python experiments/live_eval_cloudflare.py

# 3. Public RouterBench 500-DAG replay (reads routerbench_0shot.pkl)
python experiments/routerbench_dag_eval.py

# 4. Calibrated 1,000-workflow stress test, high-stakes sensitivity & figures
python experiments/benchmark.py
```

## License
MIT
