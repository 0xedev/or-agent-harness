"""OR Agent Harness: Verification- and CPM slack-aware multi-agent control plane."""

from .models import (
    EMPIRICAL_CLOUDFLARE_CATALOG,
    ModelSpec,
    StepOutcome,
    TaskNode,
    VerifierType,
    WorkflowDAG,
    WorkflowMetrics,
    load_catalog_from_eval,
)
from .dag import CPMSchedule, NodeSchedule, compute_cpm_schedule
from .router import DEFAULT_MODEL_CATALOG, RoutingDecision, SlackAwareRouter
from .escalation import (
    EscalationAction,
    EscalationDecision,
    HumanOperatorQueue,
    MDPEscalationPolicy,
)
from .envelope import (
    DeterministicExecutionGuard,
    EnvelopeValidationError,
    IntentEnvelope,
    OutboxRecord,
)
from .verifiers import (
    DeterministicRuleVerifier,
    LLMJudgeVerifier,
    SelfConfidenceVerifier,
    VerificationResult,
    compute_verifier_confusion,
    expected_calibration_error,
    overconfidence_rate,
    parse_json_object,
    wilson_ci,
)

from .calibration import BetaStats, OnlineReliabilityTracker
from .executor import DAGCascadeExecutor, LiveStepTrace, LiveWorkflowTrace
from .adapters import (
    CloudflareWorkersAIAdapter,
    LiteLLMAdapter,
    ModelAdapter,
    ModelResponse,
    OpenAICompatibleAdapter,
)

__all__ = [
    "EMPIRICAL_CLOUDFLARE_CATALOG",
    "DEFAULT_MODEL_CATALOG",
    "ModelSpec",
    "TaskNode",
    "VerifierType",
    "WorkflowDAG",
    "StepOutcome",
    "WorkflowMetrics",
    "load_catalog_from_eval",
    "CPMSchedule",
    "NodeSchedule",
    "compute_cpm_schedule",
    "RoutingDecision",
    "SlackAwareRouter",
    "EscalationAction",
    "EscalationDecision",
    "HumanOperatorQueue",
    "MDPEscalationPolicy",
    "IntentEnvelope",
    "OutboxRecord",
    "DeterministicExecutionGuard",
    "EnvelopeValidationError",
    "VerificationResult",
    "SelfConfidenceVerifier",
    "DeterministicRuleVerifier",
    "LLMJudgeVerifier",
    "parse_json_object",
    "wilson_ci",
    "expected_calibration_error",
    "overconfidence_rate",
    "compute_verifier_confusion",
    "DAGCascadeExecutor",
    "LiveStepTrace",
    "LiveWorkflowTrace",
    "ModelAdapter",
    "ModelResponse",
    "CloudflareWorkersAIAdapter",
    "LiteLLMAdapter",
    "OpenAICompatibleAdapter",
    "BetaStats",
    "OnlineReliabilityTracker",
]
