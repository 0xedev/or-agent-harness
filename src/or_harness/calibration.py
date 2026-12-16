"""Online Beta-Binomial Empirical Bayes estimator for tier accuracy and verifier FNR."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence

from .models import ModelSpec, VerifierType


@dataclass
class BetaStats:
    """Discounted Beta(alpha, beta) posterior for a Bernoulli rate."""

    alpha: float
    beta: float
    observations: int = 0
    positives: int = 0

    def mean(self) -> float:
        return self.alpha / max(1e-9, self.alpha + self.beta)

    def variance(self) -> float:
        a, b = self.alpha, self.beta
        s = a + b
        return (a * b) / max(1e-9, s * s * (s + 1.0))

    def ucb(self, z: float = 1.0) -> float:
        """Conservative upper confidence bound in [0, 1]."""
        return min(1.0, self.mean() + z * math.sqrt(self.variance()))

    def lcb(self, z: float = 1.0) -> float:
        """Conservative lower confidence bound in [0, 1]."""
        return max(0.0, self.mean() - z * math.sqrt(self.variance()))

    def update(self, success: bool, decay: float = 1.0) -> None:
        if 0.0 < decay < 1.0:
            # Exponential forgetting preserves weak prior floor while tracking drift
            self.alpha = max(0.5, self.alpha * decay)
            self.beta = max(0.5, self.beta * decay)
        if success:
            self.alpha += 1.0
            self.positives += 1
        else:
            self.beta += 1.0
        self.observations += 1


class OnlineReliabilityTracker:
    """
    Learns per-tier accuracy p_m and per-verifier false-negative rate FNR_u online
    from audited workflow outcomes without static offline lookup tables.

    Uses discounted Beta-Binomial posteriors:
      - `decay = 1.0`: stationary Empirical Bayes (optimal for stationary traffic).
      - `decay < 1.0` (e.g. 0.96): sliding-window forgetting that adapts quickly
        when a model provider drifts or prompt distributions shift mid-stream.
    """

    def __init__(
        self,
        tiers: Sequence[int] = (0, 1, 2),
        prior_acc_alpha: float = 2.0,
        prior_acc_beta: float = 1.0,
        prior_fnr_alpha: float = 1.0,
        prior_fnr_beta: float = 2.0,
        decay: float = 0.98,
        conservative_fnr_z: float = 0.5,
    ) -> None:
        self.decay = decay
        self.conservative_fnr_z = conservative_fnr_z
        # Mildly optimistic accuracy prior Beta(2, 1) -> mean 0.67 before any data
        self._tier_acc: Dict[int, BetaStats] = {
            t: BetaStats(prior_acc_alpha, prior_acc_beta) for t in tiers
        }
        # Verifier FNR posteriors keyed by VerifierType (deterministic starts near 0)
        self._verifier_fnr: Dict[VerifierType, BetaStats] = {
            VerifierType.DETERMINISTIC: BetaStats(0.2, 4.8),  # prior mean ~0.04
            VerifierType.LLM_JUDGE: BetaStats(1.0, 4.0),  # prior mean 0.20
            VerifierType.SELF_CONFIDENCE: BetaStats(prior_fnr_alpha, prior_fnr_beta),  # prior mean 0.33
        }

    def observe_step(
        self,
        tier: int,
        verifier_type: VerifierType,
        ground_truth_correct: bool,
        verifier_accepted: bool,
    ) -> None:
        """Update tier accuracy and verifier FNR posteriors from an audited step."""
        if tier not in self._tier_acc:
            self._tier_acc[tier] = BetaStats(2.0, 1.0)
        self._tier_acc[tier].update(ground_truth_correct, decay=self.decay)

        # FNR = P(verifier_accepted | ground_truth_wrong) -> update only on wrong outputs!
        if not ground_truth_correct:
            if verifier_type not in self._verifier_fnr:
                self._verifier_fnr[verifier_type] = BetaStats(1.0, 2.0)
            self._verifier_fnr[verifier_type].update(verifier_accepted, decay=self.decay)

    def observe_trace_step(
        self,
        tiers_tried: Sequence[int],
        verifier_type: VerifierType,
        verifier_passed: bool,
        audited: bool = True,
        ground_truth_correct: Optional[bool] = None,
        upstream_ok: bool = True,
    ) -> None:
        """
        Update online posteriors from a multi-tier cascade trace without survivorship bias.

        1. Zero-audit runtime signal (always observed, even when `audited=False`):
           Every rejected intermediate attempt `t in tiers_tried[:-1]` failed the verifier
           and triggered escalation. Recording those rejected attempts prevents survivorship
           bias where failed cheap-tier calls vanish after cascading to higher tiers.
        2. Upstream-clean attribution:
           Skips tier-accuracy updates when `upstream_ok=False` so a higher tier is not
           penalized for corrupted inputs produced by an upstream failure.
        3. Delayed sampled audit (`audited=True`):
           Updates the final tier's ground-truth accuracy and the verifier's FNR posterior.
        """
        if not tiers_tried or not upstream_ok:
            return

        # 1. Record every intermediate tier rejected by the verifier (zero-audit runtime signal)
        for rejected_tier in tiers_tried[:-1]:
            self.observe_step(
                tier=rejected_tier,
                verifier_type=verifier_type,
                ground_truth_correct=False,
                verifier_accepted=False,
            )

        final_tier = tiers_tried[-1]
        if audited and ground_truth_correct is not None:
            self.observe_step(
                tier=final_tier,
                verifier_type=verifier_type,
                ground_truth_correct=ground_truth_correct,
                verifier_accepted=verifier_passed,
            )
        elif not verifier_passed:
            # All tiers exhausted and rejected by runtime verifier (zero-audit signal)
            self.observe_step(
                tier=final_tier,
                verifier_type=verifier_type,
                ground_truth_correct=False,
                verifier_accepted=False,
            )

    def observation_count(self, tier: int) -> int:
        st = self._tier_acc.get(tier)
        return st.observations if st is not None else 0

    def estimated_accuracy(self, tier: int) -> float:
        st = self._tier_acc.get(tier)
        return st.mean() if st is not None else 0.70

    def estimated_fnr(self, verifier_type: VerifierType, conservative: bool = True) -> float:
        st = self._verifier_fnr.get(verifier_type)
        if st is None:
            return 0.30
        if verifier_type == VerifierType.DETERMINISTIC and st.positives == 0:
            # No false-negative leak has ever been observed on this deterministic verifier
            return 0.0
        if conservative and self.conservative_fnr_z > 0:
            return st.ucb(self.conservative_fnr_z)
        return st.mean()

    def calibrated_catalog(self, base_catalog: Sequence[ModelSpec]) -> List[ModelSpec]:
        """Return a copy of `base_catalog` with online-learned accuracy estimates."""
        updated: List[ModelSpec] = []
        for m in base_catalog:
            p_hat = max(0.10, min(0.99, self.estimated_accuracy(m.tier)))
            updated.append(
                replace(
                    m,
                    base_reliability=p_hat,
                    band_pass_rates=None,  # Pure online mean without offline bands
                )
            )
        return sorted(updated, key=lambda spec: spec.tier)

    def pareto_pruned_catalog(
        self,
        base_catalog: Sequence[ModelSpec],
        min_obs: int = 4,
        ref_input_tokens: int = 450,
        ref_output_tokens: int = 120,
    ) -> List[ModelSpec]:
        """
        Return calibrated catalog with Pareto-dominated tiers pruned online.

        A tier `m` is pruned once both `m` and a higher tier `k` have >= `min_obs`
        observations and `k` dominates `m` on cost, online accuracy, and latency
        (e.g. a fast quantized MoE Tier-2 dominating a slower, costlier dense Tier-1).
        """
        cal = self.calibrated_catalog(base_catalog)
        kept: List[ModelSpec] = []
        for m in cal:
            m_cost = m.expected_cost(ref_input_tokens, ref_output_tokens)
            m_obs = self.observation_count(m.tier)
            dominated = False
            if m_obs >= min_obs:
                for k in cal:
                    if k.tier <= m.tier or self.observation_count(k.tier) < min_obs:
                        continue
                    k_cost = k.expected_cost(ref_input_tokens, ref_output_tokens)
                    if (
                        k_cost <= m_cost
                        and k.base_reliability >= m.base_reliability
                        and (
                            k.base_latency_sec <= m.base_latency_sec * 1.15
                            or k.base_reliability >= m.base_reliability + 0.10
                        )
                    ):
                        dominated = True
                        break
            if not dominated:
                kept.append(m)
        return kept if kept else [cal[-1]]

    def snapshot(self) -> Dict[str, object]:
        return {
            "tier_accuracy": {
                str(t): {
                    "mean": round(st.mean(), 4),
                    "obs": st.observations,
                }
                for t, st in sorted(self._tier_acc.items())
            },
            "verifier_fnr": {
                vt.value: {
                    "mean": round(st.mean(), 4),
                    "ucb": round(st.ucb(self.conservative_fnr_z), 4),
                    "wrong_obs": st.observations,
                }
                for vt, st in self._verifier_fnr.items()
            },
        }
