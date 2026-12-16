# OR-ACP (`or-agent-harness`): Verification- and Slack-Aware Routing for Multi-Agent Workflows

A lightweight, zero-dependency Python library for routing and escalating multi-step LLM workflow DAGs under **imperfect runtime verification** and **finite human-operator queues**, with working **`CloudflareWorkersAIAdapter`** and **`LiteLLMAdapter`** integrations.

- **Technical Report / Preprint PDF:** [`paper/OR_Agent_Control_Plane.pdf`](paper/OR_Agent_Control_Plane.pdf)
- **Core Library:** `src/or_harness/` (`dag.py`, `router.py`, `verifiers.py`, `escalation.py`, `executor.py`, `envelope.py`)
- **Provider Adapters:** `src/or_harness/adapters/` (`cloudflare.py`, `litellm_adapter.py`)
- **Tests:** `14/14` passing (`python -m unittest discover -s tests -v`)

## Core Finding: Why Naive Tier-0 Cascading Breaks Without an Oracle

Offline cascading papers (e.g., FrugalGPT) typically assume an idealized oracle verifier that catches every small-model error. Measuring three live Cloudflare Workers AI tiers across 150 commerce, dispatch, and policy tasks (450 inference calls + 60 live LLM-Judge calls, 0 API errors) reveals why that fails in practice:

- **`llama-3.2-3b` reports confidence &ge; 0.80 on 96.7% of its wrong answers** (`ECE = 0.396`; `100.0%` false-negative rate on Nigerian Pidgin / code-switched intent tasks).
- **Deterministic rule checks** catch **91.9%** of Tier-0 arithmetic mistakes at `0ms` latency and `USD 0` extra cost (`8.1%` FNR, `0%` FPR), but catch `0%` of semantic intent misclassifications.
- **A live `17B` LLM-Judge** catches **81.8%** of Tier-0 mistakes (`18.2%` FNR), but adds **5.01s** latency—making `T0 (1.41s) + Judge (5.01s)` nearly 3x slower than calling `70B (2.15s)` directly.

**OR-ACP** solves this without hand-labeled per-step difficulty priors (`use_difficulty_prior=False`):
1. **Verification-Aware Starting Tiers:** Starts cheap at Tier 0 *only* on steps with low-FNR verification (e.g., deterministic schema/arithmetic rules), while skipping Tier 0 on noisy semantic steps when expected silent-error risk outweighs token savings.
2. **CPM Critical-Path Crashing:** Lets off-critical parallel branches (`slack > 0`) absorb cascade retries inside free float, upgrading only zero-slack critical-path nodes to meet workflow SLAs under hard budgets.
3. **Queue-Aware Escalation:** Compares AI retry/escalation against live wait time `W_H(t)` in a discrete-event *c*-server FIFO human-operator queue using a cost-equality threshold `W*(u)`.

## Experimental Summary

### 1. Live Cloudflare Workers AI Calibration (150 Tasks &times; 3 Tiers = 450 Calls, 0 API Errors)
| Model Tier | Overall [95% CI] | Easy (50) | Med (50) | Hard (50) | Mean Lat | Neurons | Conf (Wrong) | ECE | Overconf@0.8 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cf-llama-3.2-3b` (T0) | 60.0% [52.0, 67.5] | 100.0% | 34.0% | 46.0% | **1.41s** | **292 (1.0x)** | 0.944 | 0.396 | **96.7%** |
| `cf-llama-4-scout-17b` (T1) | 70.7% [62.9, 77.4] | 100.0% | **46.0%** | 66.0% | 3.24s | 1,047 (3.6x) | 0.859 | 0.248 | 86.4% |
| `cf-llama-3.3-70b` (T2) | **73.3% [65.7, 79.8]** | 100.0% | **46.0%** | **74.0%** | 2.15s | 1,924 (6.6x) | **0.348** | **0.053** | **35.0%** |

### 2. Live 4-Step End-to-End Commerce DAGs (n=20, 282 Fresh Live Calls, No Oracle)
| Strategy | E2E Success [95% CI] | Silent Err | HITL | Mean Lat | p95 Lat | Neurons | Calls |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct_T0` (3B) | 25.0% [11.2, 46.9] | 15 (75%) | 0 | **3.84s** | **4.32s** | **141.35** | 80 |
| `FrugalGPT_SelfConf` (Always T0) | 25.0% [11.2, 46.9] | 15 (75%) | 0 | **3.84s** | **4.32s** | **141.35** | 80 |
| `FrugalGPT_SameVerif` (T0 + Same Verif.) | 25.0% [11.2, 46.9] | 5 (25%) | 10 | 6.82s | 8.75s | 397.0 | 107 |
| `Direct_T1_SameVerif` (17B + Same Verif.) | 50.0% [29.9, 70.1] | 2 (10%) | 10 | 6.07s | 7.52s | 537.0 | 80 |
| `Direct_T2_SameVerif` (70B + Same Verif.) | 60.0% [38.7, 78.1] | **0 (0%)** | 11 | 5.76s | 7.19s | 908.6 | 80 |
| **OR-ACP (Ours, No Difficulty Oracle)** | **65.0% [43.3, 81.9]** | **0 (0%)** | **10** | 7.87s | 9.95s | 849.1 | 107 |

### 3. Non-Oracle `RouterBench` 500-DAG Replay (Realistic FNR = 30%, SLA = 24s, CRN)
| Strategy | Wf. Success | Silent Err | LLM (USD) | Ops (USD) | Gen. Cost (USD) | p95 (s) | HITL | Peak Q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct_T2` (GPT-4, no HITL) | 38.4% | 422 | 12.41 | 12.41 | 856.41 | 17.4 | 0 | 0 |
| `StaticHITL` (No Cascade) | 65.8% | 192 | 0.37 | 330.22 | 714.22 | 11,303.7 | 1,466 | 542 |
| `FrugalGPT` (Always T0) | 39.8% | 408 | **3.51** | **53.46** | 869.46 | 137.4 | 222 | 14 |
| **OR-ACP Full (Ours)** | **91.0%** | **46** | 11.12 | 77.27 | **169.27 (-80.5%)** | 202.8 | 294 | 24 |

*(Under an idealized oracle `FNR = 0%`, OR-ACP converges identically to FrugalGPT: `99.2%` success, `USD 77.60`.)*

### 4. Live-Calibrated 1,000-Workflow Stress Test (16 wf/min, 3 Operators, SLA = 22s, &Lambda; = USD 5)
| Strategy | LLM (USD) | Ops (USD) | Silent Err | Gen. Cost (USD) | p50 (s) | p95 (s) | SLA Viol. | HITL | Peak Q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct_T1` (17B) | 43.00 | 43.00 | 2,390 | 11,995.5 | 18.0 | 25.0 | 18.3% | 0 | 0 |
| `Direct_T2` (70B) | 79.03 | 79.03 | 2,268 | 11,419.0 | 11.8 | 16.3 | 0.0% | 0 | 0 |
| `StaticHITL` | 31.37 | 511.30 | **450** | 119,052.4 | 20,037.3 | 37,764.9 | 93.5% | 2,133 | 1,160 |
| `FrugalGPT` (Always T0) | **34.42** | **117.44** | 628 | 5,233.2 | 16.9 | **1,643.2** | 36.1% | 369 | 109 |
| `Ablation` (Verif+CPM Only) | 42.66 | 227.38 | 507 | 22,300.7 | 1,634.1 | 9,761.8 | 62.6% | 821 | 472 |
| **OR-ACP Full (Ours)** | 50.44 | 131.44 | 567 | **4,755.7 (-9.1%)** | **16.5** | 1,817.9 | **34.1%** | **360** | **98** |

## Quick Usage (LiteLLM or Cloudflare Workers AI)
```python
from or_harness import (
    DAGCascadeExecutor,
    DEFAULT_MODEL_CATALOG,
    DeterministicRuleVerifier,
    TaskNode,
    VerifierType,
    WorkflowDAG,
)
from or_harness.adapters import LiteLLMAdapter  # or CloudflareWorkersAIAdapter

dag = WorkflowDAG.from_nodes(
    "order_flow",
    [
        TaskNode("intent", "Parse Intent", verifier_type=VerifierType.SELF_CONFIDENCE, verifier_fnr=0.95),
        TaskNode("quote", "Quote Math", ("intent",), verifier_type=VerifierType.DETERMINISTIC, verifier_fnr=0.0),
    ],
    sla_latency_sec=15.0,
)
adapter = LiteLLMAdapter()  # requires `pip install litellm`
executor = DAGCascadeExecutor(adapter, DEFAULT_MODEL_CATALOG, system_prompt="Return raw JSON.")
```

## Reproduce Everything
```bash
# 1. Unit tests (14/14: CPM, verifiers, queue invariants, Cloudflare & LiteLLM adapters)
python -m unittest discover -s tests -v

# 2. Live 150-task Cloudflare calibration + 60 live LLM-Judge calls
python experiments/live_eval_cloudflare.py

# 3. Live 20 end-to-end 4-step commerce DAGs on Cloudflare Workers AI
python experiments/live_dag_eval.py
python experiments/plot_live_eval_v3.py

# 4. Non-oracle RouterBench 500-DAG replay (requires routerbench_0shot.pkl)
python experiments/routerbench_dag_eval.py

# 5. Calibrated 1,000-workflow stress test, 2D regime phase map & crossover plot
python experiments/benchmark.py
```

## Scope & Limitations
OR-ACP is designed for **multi-step workflow DAGs** with parallel slack, mixed verifiers, and finite human-review capacity. On **1-step synchronous chat turns** or **low-stakes tasks** (`error penalty <= USD 0.25`), our phase map shows that direct routing (`Direct_T1`) or simple `FrugalGPT` is simpler and cheaper.

## License
MIT
