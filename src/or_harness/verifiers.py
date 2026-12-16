"""Non-oracle runtime verifiers and calibration statistics for cascading workflows."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a runtime non-oracle check on a candidate LLM output."""

    passed: bool
    confidence: float
    verifier_name: str
    reason: str
    latency_sec: float = 0.0
    cost_usd: float = 0.0
    parsed_payload: Optional[Dict[str, Any]] = None


def parse_json_object(raw_text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Parse a JSON dict from model text. Returns (obj, was_strict_raw_json)."""
    stripped = raw_text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            pass
    return None, False


class SelfConfidenceVerifier:
    """
    Accepts an output if it parses as JSON, contains required fields, and reports
    a self-assessed `confidence` >= threshold.

    In practice, small models are frequently overconfident on out-of-distribution
    or noisy inputs, yielding a high false-negative rate (silent errors).
    """

    def __init__(
        self,
        threshold: float = 0.80,
        required_fields: Sequence[str] = (),
        confidence_key: str = "confidence",
    ) -> None:
        self.threshold = threshold
        self.required_fields = tuple(required_fields)
        self.confidence_key = confidence_key

    def verify(self, raw_text: str) -> VerificationResult:
        t0 = time.perf_counter()
        parsed, _ = parse_json_object(raw_text)
        if parsed is None:
            return VerificationResult(
                passed=False,
                confidence=0.0,
                verifier_name="self_confidence",
                reason="invalid_json",
                latency_sec=time.perf_counter() - t0,
            )

        missing = [f for f in self.required_fields if f not in parsed or parsed[f] is None]
        if missing:
            return VerificationResult(
                passed=False,
                confidence=0.0,
                verifier_name="self_confidence",
                reason=f"missing_fields:{missing}",
                latency_sec=time.perf_counter() - t0,
                parsed_payload=parsed,
            )

        raw_conf = parsed.get(self.confidence_key, 0.5)
        try:
            conf = float(raw_conf)
            if conf > 1.0 and conf <= 100.0:
                conf = conf / 100.0
            conf = max(0.0, min(1.0, conf))
        except (TypeError, ValueError):
            conf = 0.0

        passed = conf >= self.threshold
        return VerificationResult(
            passed=passed,
            confidence=conf,
            verifier_name="self_confidence",
            reason="ok" if passed else f"low_confidence:{conf:.2f}<{self.threshold:.2f}",
            latency_sec=time.perf_counter() - t0,
            parsed_payload=parsed,
        )


class DeterministicRuleVerifier:
    """
    Zero-LLM-cost deterministic check over parsed JSON outputs.

    Enforces schema completeness, numeric bounds, and optional domain invariants
    (e.g., arithmetic conservation, allowed enum values, foreign-key membership).
    Catches structural/math violations reliably, but cannot catch subtle semantic
    misclassifications that still satisfy the schema.
    """

    def __init__(
        self,
        required_fields: Sequence[str] = (),
        rule_fn: Optional[Callable[[Dict[str, Any]], Tuple[bool, str]]] = None,
        max_monetary_amount: Optional[float] = None,
    ) -> None:
        self.required_fields = tuple(required_fields)
        self.rule_fn = rule_fn
        self.max_monetary_amount = max_monetary_amount

    def verify(self, raw_text: str) -> VerificationResult:
        t0 = time.perf_counter()
        parsed, _ = parse_json_object(raw_text)
        if parsed is None:
            return VerificationResult(
                passed=False,
                confidence=0.0,
                verifier_name="deterministic_rule",
                reason="invalid_json",
                latency_sec=time.perf_counter() - t0,
            )

        missing = [f for f in self.required_fields if f not in parsed or parsed[f] is None]
        if missing:
            return VerificationResult(
                passed=False,
                confidence=0.0,
                verifier_name="deterministic_rule",
                reason=f"missing_fields:{missing}",
                latency_sec=time.perf_counter() - t0,
                parsed_payload=parsed,
            )

        if self.max_monetary_amount is not None and "amount" in parsed:
            amt = parsed["amount"]
            if not isinstance(amt, (int, float)) or amt <= 0 or amt > self.max_monetary_amount:
                return VerificationResult(
                    passed=False,
                    confidence=0.0,
                    verifier_name="deterministic_rule",
                    reason=f"amount_out_of_bounds:{amt}",
                    latency_sec=time.perf_counter() - t0,
                    parsed_payload=parsed,
                )

        if self.rule_fn is not None:
            ok, msg = self.rule_fn(parsed)
            if not ok:
                return VerificationResult(
                    passed=False,
                    confidence=0.0,
                    verifier_name="deterministic_rule",
                    reason=f"rule_failed:{msg}",
                    latency_sec=time.perf_counter() - t0,
                    parsed_payload=parsed,
                )

        return VerificationResult(
            passed=True,
            confidence=1.0,
            verifier_name="deterministic_rule",
            reason="ok",
            latency_sec=time.perf_counter() - t0,
            parsed_payload=parsed,
        )


class LLMJudgeVerifier:
    """
    Secondary LLM verifier that grades whether a candidate JSON answer satisfies
    the task instructions and constraints.

    Accepts any callable `judge_fn(prompt: str) -> Tuple[str, float, float]`
    returning `(raw_json_response, latency_sec, cost_usd)`.
    """

    def __init__(
        self,
        judge_fn: Callable[[str], Tuple[str, float, float]],
        required_fields: Sequence[str] = (),
        min_score: float = 0.80,
    ) -> None:
        self.judge_fn = judge_fn
        self.required_fields = tuple(required_fields)
        self.min_score = min_score

    def verify(self, task_prompt: str, raw_candidate: str) -> VerificationResult:
        parsed, _ = parse_json_object(raw_candidate)
        if parsed is None:
            return VerificationResult(
                passed=False,
                confidence=0.0,
                verifier_name="llm_judge",
                reason="invalid_json_before_judge",
            )
        missing = [f for f in self.required_fields if f not in parsed or parsed[f] is None]
        if missing:
            return VerificationResult(
                passed=False,
                confidence=0.0,
                verifier_name="llm_judge",
                reason=f"missing_fields:{missing}",
                parsed_payload=parsed,
            )

        judge_prompt = (
            "You are a strict verification critic. Check whether the candidate JSON "
            "correctly and completely satisfies the task prompt, arithmetic, and policy rules.\n"
            f"TASK:\n{task_prompt}\n\n"
            f"CANDIDATE JSON:\n{json.dumps(parsed)}\n\n"
            'Return ONLY raw JSON: {"verdict": "pass" or "fail", "score": float in [0,1], "reason": string}'
        )
        raw_judge, lat_sec, cost_usd = self.judge_fn(judge_prompt)
        j_obj, _ = parse_json_object(raw_judge)
        if j_obj is None:
            return VerificationResult(
                passed=False,
                confidence=0.0,
                verifier_name="llm_judge",
                reason="judge_unparseable",
                latency_sec=lat_sec,
                cost_usd=cost_usd,
                parsed_payload=parsed,
            )

        verdict = str(j_obj.get("verdict", "fail")).strip().lower()
        try:
            score = float(j_obj.get("score", 1.0 if verdict == "pass" else 0.0))
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(1.0, score))
        passed = verdict == "pass" and score >= self.min_score
        return VerificationResult(
            passed=passed,
            confidence=score,
            verifier_name="llm_judge",
            reason=str(j_obj.get("reason", verdict))[:120],
            latency_sec=lat_sec,
            cost_usd=cost_usd,
            parsed_payload=parsed,
        )


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score confidence interval (returned as proportions in [0, 1])."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    n_bins: int = 5,
) -> float:
    """Expected Calibration Error (ECE) over `n_bins` equal-width confidence bins."""
    n = len(confidences)
    if n == 0 or len(correct) != n:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, c in enumerate(confidences)
            if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)
        ]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(1.0 for i in idxs if correct[i]) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return ece


def overconfidence_rate(
    confidences: Sequence[float],
    correct: Sequence[bool],
    threshold: float = 0.80,
) -> float:
    """Fraction of WRONG answers where the model still reported confidence >= threshold."""
    wrong_idxs = [i for i, ok in enumerate(correct) if not ok]
    if not wrong_idxs:
        return 0.0
    overconf = sum(1 for i in wrong_idxs if confidences[i] >= threshold)
    return overconf / len(wrong_idxs)


def compute_verifier_confusion(
    verifier_accepted: Sequence[bool],
    ground_truth_correct: Sequence[bool],
) -> Dict[str, float]:
    """
    Compute verifier error metrics against ground truth.

    Convention (error detection):
      - False Negative (FN): ground truth is WRONG, yet verifier ACCEPTED it (silent error!)
      - True Negative (TN):  ground truth is WRONG, and verifier REJECTED it (caught error!)
      - True Positive (TP):  ground truth is CORRECT, and verifier ACCEPTED it
      - False Positive (FP): ground truth is CORRECT, yet verifier REJECTED it (unnecessary cascade)
    """
    tp = fp = tn = fn = 0
    for acc, ok in zip(verifier_accepted, ground_truth_correct):
        if ok and acc:
            tp += 1
        elif ok and not acc:
            fp += 1
        elif not ok and acc:
            fn += 1
        else:
            tn += 1
    total_wrong = fn + tn
    total_right = tp + fp
    fnr = (fn / total_wrong) if total_wrong > 0 else 0.0
    fpr = (fp / total_right) if total_right > 0 else 0.0
    catch_rate = (tn / total_wrong) if total_wrong > 0 else 1.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "fnr": fnr,
        "fpr": fpr,
        "error_catch_rate": catch_rate,
    }
