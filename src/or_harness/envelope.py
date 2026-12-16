"""Deterministic execution envelopes & transactional outbox idempotency guard."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Sequence


class EnvelopeValidationError(ValueError):
    """Raised when an LLM-proposed action violates deterministic schema/policy rules."""


@dataclass(frozen=True)
class IntentEnvelope:
    """
    Canonical, SHA-256 hashed execution envelope ("LLM plans, backend executes").

    Every side-effecting tool invocation is serialized into a deterministic payload,
    validated against required schema fields and policy bounds, and bound to a unique
    idempotency key before crossing the execution boundary.
    """

    workflow_id: str
    node_id: str
    idempotency_key: str
    action_type: str
    payload: Dict[str, Any]
    envelope_hash: str

    @classmethod
    def create(
        cls,
        workflow_id: str,
        node_id: str,
        action_type: str,
        payload: Dict[str, Any],
        required_fields: Sequence[str] = (),
        max_monetary_amount: float | None = None,
    ) -> "IntentEnvelope":
        # 1. Deterministic schema validation
        missing = [f for f in required_fields if f not in payload or payload[f] is None]
        if missing:
            raise EnvelopeValidationError(
                f"Missing required schema fields for '{node_id}': {missing}"
            )

        # 2. Deterministic policy bounds check (e.g., prevent hallucinated negative/huge prices)
        if max_monetary_amount is not None and "amount" in payload:
            amt = payload["amount"]
            if not isinstance(amt, (int, float)) or amt <= 0 or amt > max_monetary_amount:
                raise EnvelopeValidationError(
                    f"Amount {amt!r} violates deterministic policy bounds (0, {max_monetary_amount}]"
                )

        idempotency_key = f"{workflow_id}:{node_id}:{action_type}"
        canonical = json.dumps(
            {
                "workflow_id": workflow_id,
                "node_id": node_id,
                "idempotency_key": idempotency_key,
                "action_type": action_type,
                "payload": payload,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        return cls(
            workflow_id=workflow_id,
            node_id=node_id,
            idempotency_key=idempotency_key,
            action_type=action_type,
            payload=dict(payload),
            envelope_hash=digest,
        )


@dataclass
class OutboxRecord:
    """Committed transactional outbox entry guaranteeing exactly-once side effects."""

    idempotency_key: str
    envelope_hash: str
    status: str  # "COMMITTED"
    executions: int = 1
    duplicates_blocked: int = 0


@dataclass
class DeterministicExecutionGuard:
    """
    In-memory simulation of a PostgreSQL transactional outbox + idempotency ledger.

    Prevents:
      1. Schema/policy-violating hallucinated tool calls from mutating state.
      2. Duplicate side effects when workers crash or subagents retry mid-flight.
    """

    outbox: Dict[str, OutboxRecord] = field(default_factory=dict)
    total_blocked_duplicates: int = 0
    total_rejected_envelopes: int = 0

    def commit_side_effect(self, envelope: IntentEnvelope) -> tuple[bool, OutboxRecord]:
        """
        Execute side effect idempotently.

        Returns:
            (executed_now, record) where executed_now is False if the idempotency_key
            was already committed (duplicate retry safely deduplicated).
        """
        existing = self.outbox.get(envelope.idempotency_key)
        if existing is not None:
            existing.duplicates_blocked += 1
            self.total_blocked_duplicates += 1
            return False, existing

        rec = OutboxRecord(
            idempotency_key=envelope.idempotency_key,
            envelope_hash=envelope.envelope_hash,
            status="COMMITTED",
        )
        self.outbox[envelope.idempotency_key] = rec
        return True, rec
