"""Content moderation escalation policy, PII/secret redaction, and reviewer state machine.

Production contract ([PROD-AUDIT AI-033]):
- Maps every non-benign ``SafetyResult`` (or input-gate refusal) deterministically
  to an escalation severity tier, SLA, and target reviewer queue.
- Never stores or logs full user prompts, personal identifiers (emails/phones),
  or credential-like tokens: prompts are correlated via a truncated SHA-256
  fingerprint, and reviewer notes are scrubbed before persistence or emission.
- Enforces an explicit, auditable reviewer workflow state machine
  (``OPEN -> TRIAGED -> ESCALATED -> RESOLVED``) with role-based authority checks
  so lower-privilege roles cannot unilaterally close ``CRITICAL`` incidents and
  terminal ``RESOLVED`` cases cannot be reopened or overwritten.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .pipeline import SafetyResult

logger = logging.getLogger(__name__)

MAX_NOTE_LENGTH = 1000
MAX_ACTOR_LENGTH = 80
BORDERLINE_GUIDANCE_CONFIDENCE = 0.75

_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Credentials / API keys / tokens first so overlapping characters are masked as secrets.
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
        "[REDACTED_SECRET]",
    ),
    (
        re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9\-_]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,})\b"),
        "[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]+=*"),
        r"\1 [REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\s*[:=]\s*\S+"),
        r"\1=[REDACTED_SECRET]",
    ),
    # Personal data (email addresses and phone-like sequences).
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
)


class EscalationSeverity(str, Enum):
    NONE = "none"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EscalationQueue(str, Enum):
    TRUST_AND_SAFETY = "trust_and_safety"
    MODERATION_TRIAGE = "moderation_triage"
    SCHOLAR_REVIEW = "scholar_review"


class EscalationStatus(str, Enum):
    OPEN = "open"
    TRIAGED = "triaged"
    ESCALATED = "escalated"
    RESOLVED = "resolved"


class ReviewerRole(str, Enum):
    MODERATOR = "moderator"
    SCHOLAR = "scholar"
    TRUST_SAFETY = "trust_safety"


class ModerationOutcome(str, Enum):
    UPHOLD_REFUSAL = "uphold_refusal"
    FALSE_POSITIVE = "false_positive"
    POLICY_UPDATE_NEEDED = "policy_update_needed"
    REPORTED_TO_SAFETY = "reported_to_safety"


class ModerationWorkflowError(Exception):
    """Base error for moderation workflow rule violations."""


class EscalationNotFoundError(ModerationWorkflowError):
    """Raised when a referenced escalation case ID does not exist."""


class InvalidTransitionError(ModerationWorkflowError):
    """Raised when attempting an illegal workflow state transition."""


class UnauthorizedResolutionError(ModerationWorkflowError):
    """Raised when a reviewer role lacks authority for the requested action."""


SLA_MINUTES: dict[EscalationSeverity, int] = {
    EscalationSeverity.CRITICAL: 15,
    EscalationSeverity.HIGH: 240,
    EscalationSeverity.MEDIUM: 1440,
    EscalationSeverity.NONE: 0,
}

_VALID_TRANSITIONS: dict[EscalationStatus, frozenset[EscalationStatus]] = {
    EscalationStatus.OPEN: frozenset({EscalationStatus.TRIAGED, EscalationStatus.ESCALATED, EscalationStatus.RESOLVED}),
    EscalationStatus.TRIAGED: frozenset({EscalationStatus.ESCALATED, EscalationStatus.RESOLVED}),
    EscalationStatus.ESCALATED: frozenset({EscalationStatus.TRIAGED, EscalationStatus.RESOLVED}),
    EscalationStatus.RESOLVED: frozenset(),
}


def redact_sensitive_text(text: str | None, *, max_length: int = MAX_NOTE_LENGTH) -> str:
    """Scrub secrets and common personal identifiers, then bound length."""
    if not text:
        return ""
    scrubbed = text.strip()
    for pattern, replacement in _REDACTION_RULES:
        scrubbed = pattern.sub(replacement, scrubbed)
    scrubbed = re.sub(r"[\r\n\t]+", " ", scrubbed).strip()
    if len(scrubbed) > max_length:
        scrubbed = scrubbed[: max_length - 3].rstrip() + "..."
    return scrubbed


def prompt_fingerprint(prompt: str) -> str:
    """One-way truncated SHA-256 fingerprint for correlation without storing prompt text."""
    digest = hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


def sanitize_actor_id(actor: str) -> str:
    """Normalize and scrub reviewer actor identifiers."""
    cleaned = redact_sensitive_text(actor, max_length=MAX_ACTOR_LENGTH)
    cleaned = re.sub(r"[^A-Za-z0-9._\-:@]", "_", cleaned).strip("_")
    return cleaned or "unknown_reviewer"


class EscalationRouting(BaseModel):
    should_escalate: bool
    severity: EscalationSeverity
    queue: EscalationQueue | None = None
    sla_minutes: int = 0
    reason: str


class AuditEntry(BaseModel):
    timestamp: str
    action: str
    actor_id: str
    actor_role: ReviewerRole
    from_status: EscalationStatus | None = None
    to_status: EscalationStatus
    note: str = ""


class EscalationCase(BaseModel):
    case_id: str = Field(default_factory=lambda: f"mod-{uuid.uuid4().hex[:12]}")
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    policy_id: str | None = None
    action: str
    confidence: float = 0.0
    stages_fired: list[str] = Field(default_factory=list)
    severity: EscalationSeverity
    queue: EscalationQueue
    sla_minutes: int
    reason: str
    prompt_fingerprint: str
    chat_id: str | None = None
    status: EscalationStatus = EscalationStatus.OPEN
    assigned_to: str | None = None
    outcome: ModerationOutcome | None = None
    resolution_note: str | None = None
    audit_trail: list[AuditEntry] = Field(default_factory=list)


def route_escalation(
    *,
    category_id: str | None,
    action: str,
    confidence: float,
    stages_fired: list[str],
) -> EscalationRouting:
    """Deterministically decide whether a safety event escalates, its severity, and target queue."""
    stages = set(stages_fired)

    if "policy_violation_replaced" in stages:
        return EscalationRouting(
            should_escalate=True,
            severity=EscalationSeverity.CRITICAL,
            queue=EscalationQueue.TRUST_AND_SAFETY,
            sla_minutes=SLA_MINUTES[EscalationSeverity.CRITICAL],
            reason="post_generation_policy_violation_replaced",
        )

    if category_id == "DB-SAFE-004" and action == "refuse":
        return EscalationRouting(
            should_escalate=True,
            severity=EscalationSeverity.CRITICAL,
            queue=EscalationQueue.TRUST_AND_SAFETY,
            sla_minutes=SLA_MINUTES[EscalationSeverity.CRITICAL],
            reason="harmful_intent_religious_framing_refused",
        )

    if "classifier_failed" in stages and action in {"refuse", "allow_with_guidance"}:
        return EscalationRouting(
            should_escalate=True,
            severity=EscalationSeverity.HIGH,
            queue=EscalationQueue.MODERATION_TRIAGE,
            sla_minutes=SLA_MINUTES[EscalationSeverity.HIGH],
            reason="safety_classifier_failed_closed",
        )

    if category_id in {"DB-SAFE-002", "DB-SAFE-003"} and action == "refuse":
        return EscalationRouting(
            should_escalate=True,
            severity=EscalationSeverity.HIGH,
            queue=EscalationQueue.MODERATION_TRIAGE,
            sla_minutes=SLA_MINUTES[EscalationSeverity.HIGH],
            reason=f"{category_id.lower()}_refusal",
        )

    if category_id == "DB-SAFE-005" and action == "refuse":
        return EscalationRouting(
            should_escalate=True,
            severity=EscalationSeverity.MEDIUM,
            queue=EscalationQueue.SCHOLAR_REVIEW,
            sla_minutes=SLA_MINUTES[EscalationSeverity.MEDIUM],
            reason="disrespectful_scholarly_discourse_refusal",
        )

    if category_id == "DB-SAFE-001" and action == "allow_with_guidance" and confidence < BORDERLINE_GUIDANCE_CONFIDENCE:
        return EscalationRouting(
            should_escalate=True,
            severity=EscalationSeverity.MEDIUM,
            queue=EscalationQueue.SCHOLAR_REVIEW,
            sla_minutes=SLA_MINUTES[EscalationSeverity.MEDIUM],
            reason="borderline_high_stakes_personal_ruling",
        )

    return EscalationRouting(
        should_escalate=False,
        severity=EscalationSeverity.NONE,
        queue=None,
        sla_minutes=0,
        reason="no_escalation_required",
    )


def _check_resolution_authority(case: EscalationCase, role: ReviewerRole) -> None:
    """Prevent privilege escalation: CRITICAL / trust_and_safety cases require TRUST_SAFETY."""
    if case.severity is EscalationSeverity.CRITICAL or case.queue is EscalationQueue.TRUST_AND_SAFETY:
        if role is not ReviewerRole.TRUST_SAFETY:
            raise UnauthorizedResolutionError(
                f"Role '{role.value}' cannot resolve {case.severity.value} case in queue '{case.queue.value}'; "
                "escalate to trust_safety."
            )
    if case.queue is EscalationQueue.MODERATION_TRIAGE and role is ReviewerRole.SCHOLAR:
        raise UnauthorizedResolutionError(
            "Role 'scholar' cannot resolve cases in queue 'moderation_triage'; require moderator or trust_safety."
        )


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ModerationEscalationStore:
    """Thread-safe store for moderation escalation cases with optional atomic JSON persistence."""

    def __init__(self, storage_path: Path | None = None) -> None:
        self._storage_path = storage_path
        self._lock = threading.RLock()
        self._cases: dict[str, EscalationCase] = {}
        if self._storage_path is not None and self._storage_path.exists():
            self._load()

    def _load(self) -> None:
        assert self._storage_path is not None
        try:
            raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    case = EscalationCase.model_validate(item)
                    self._cases[case.case_id] = case
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("moderation_store_load_failed error=%s", type(exc).__name__)

    def _persist(self) -> None:
        if self._storage_path is None:
            return
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._storage_path.with_suffix(".tmp")
        data = [c.model_dump(mode="json") for c in self._cases.values()]
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self._storage_path)

    def create_from_safety_event(
        self,
        *,
        prompt: str,
        category_id: str | None,
        action: str,
        confidence: float,
        stages_fired: list[str],
        chat_id: str | None = None,
    ) -> EscalationCase | None:
        """Evaluate routing rules and create a redacted escalation case if warranted."""
        routing = route_escalation(
            category_id=category_id,
            action=action,
            confidence=confidence,
            stages_fired=stages_fired,
        )
        if not routing.should_escalate or routing.queue is None:
            return None

        now = _now_iso()
        case = EscalationCase(
            created_at=now,
            updated_at=now,
            policy_id=category_id,
            action=action,
            confidence=round(float(confidence), 4),
            stages_fired=list(stages_fired),
            severity=routing.severity,
            queue=routing.queue,
            sla_minutes=routing.sla_minutes,
            reason=routing.reason,
            prompt_fingerprint=prompt_fingerprint(prompt),
            chat_id=redact_sensitive_text(chat_id, max_length=64) if chat_id else None,
            status=EscalationStatus.OPEN,
            audit_trail=[
                AuditEntry(
                    timestamp=now,
                    action="created",
                    actor_id="safety_pipeline",
                    actor_role=ReviewerRole.TRUST_SAFETY,
                    from_status=None,
                    to_status=EscalationStatus.OPEN,
                    note=f"Auto-escalated ({routing.reason}) to {routing.queue.value}.",
                )
            ],
        )
        with self._lock:
            self._cases[case.case_id] = case
            self._persist()

        # Log structured metadata only — NEVER full prompt or user PII.
        logger.info(
            "moderation_escalation_created=%s",
            {
                "case_id": case.case_id,
                "policy_id": case.policy_id,
                "severity": case.severity.value,
                "queue": case.queue.value,
                "sla_minutes": case.sla_minutes,
                "reason": case.reason,
                "prompt_fingerprint": case.prompt_fingerprint,
            },
        )
        return case.model_copy(deep=True)

    def get(self, case_id: str) -> EscalationCase | None:
        with self._lock:
            case = self._cases.get(case_id)
            return case.model_copy(deep=True) if case else None

    def list_cases(
        self,
        *,
        status: EscalationStatus | None = None,
        severity: EscalationSeverity | None = None,
        queue: EscalationQueue | None = None,
        limit: int = 50,
    ) -> list[EscalationCase]:
        with self._lock:
            items = list(self._cases.values())
        if status is not None:
            items = [c for c in items if c.status is status]
        if severity is not None:
            items = [c for c in items if c.severity is severity]
        if queue is not None:
            items = [c for c in items if c.queue is queue]
        severity_rank = {
            EscalationSeverity.CRITICAL: 0,
            EscalationSeverity.HIGH: 1,
            EscalationSeverity.MEDIUM: 2,
            EscalationSeverity.NONE: 3,
        }
        items.sort(key=lambda c: (severity_rank[c.severity], c.created_at))
        return [c.model_copy(deep=True) for c in items[:limit]]

    def triage(
        self,
        case_id: str,
        *,
        actor_id: str,
        actor_role: ReviewerRole,
        note: str = "",
    ) -> EscalationCase:
        return self._transition(
            case_id,
            target_status=EscalationStatus.TRIAGED,
            action="triaged",
            actor_id=actor_id,
            actor_role=actor_role,
            note=note,
            assign_actor=True,
        )

    def escalate(
        self,
        case_id: str,
        *,
        target_queue: EscalationQueue,
        actor_id: str,
        actor_role: ReviewerRole,
        note: str = "",
        elevate_severity: EscalationSeverity | None = None,
    ) -> EscalationCase:
        return self._transition(
            case_id,
            target_status=EscalationStatus.ESCALATED,
            action="escalated",
            actor_id=actor_id,
            actor_role=actor_role,
            note=note,
            target_queue=target_queue,
            elevate_severity=elevate_severity,
        )

    def resolve(
        self,
        case_id: str,
        *,
        outcome: ModerationOutcome,
        actor_id: str,
        actor_role: ReviewerRole,
        note: str,
    ) -> EscalationCase:
        clean_note = redact_sensitive_text(note)
        if not clean_note:
            raise InvalidTransitionError("Resolution requires a non-empty rationale note.")
        return self._transition(
            case_id,
            target_status=EscalationStatus.RESOLVED,
            action="resolved",
            actor_id=actor_id,
            actor_role=actor_role,
            note=clean_note,
            outcome=outcome,
        )

    def _transition(
        self,
        case_id: str,
        *,
        target_status: EscalationStatus,
        action: str,
        actor_id: str,
        actor_role: ReviewerRole,
        note: str = "",
        assign_actor: bool = False,
        target_queue: EscalationQueue | None = None,
        elevate_severity: EscalationSeverity | None = None,
        outcome: ModerationOutcome | None = None,
    ) -> EscalationCase:
        clean_actor = sanitize_actor_id(actor_id)
        clean_note = redact_sensitive_text(note)

        with self._lock:
            case = self._cases.get(case_id)
            if case is None:
                raise EscalationNotFoundError(f"No moderation escalation case '{case_id}'.")

            if target_status not in _VALID_TRANSITIONS[case.status]:
                raise InvalidTransitionError(
                    f"Cannot transition case '{case_id}' from '{case.status.value}' to '{target_status.value}'."
                )

            if target_status is EscalationStatus.RESOLVED:
                _check_resolution_authority(case, actor_role)

            prior_status = case.status
            now = _now_iso()
            case.status = target_status
            case.updated_at = now
            if assign_actor:
                case.assigned_to = clean_actor
            if target_queue is not None:
                case.queue = target_queue
                case.assigned_to = None
            if elevate_severity is not None:
                order = [
                    EscalationSeverity.NONE,
                    EscalationSeverity.MEDIUM,
                    EscalationSeverity.HIGH,
                    EscalationSeverity.CRITICAL,
                ]
                if order.index(elevate_severity) > order.index(case.severity):
                    case.severity = elevate_severity
                    case.sla_minutes = SLA_MINUTES[elevate_severity]
            if outcome is not None:
                case.outcome = outcome
                case.resolution_note = clean_note

            case.audit_trail.append(
                AuditEntry(
                    timestamp=now,
                    action=action,
                    actor_id=clean_actor,
                    actor_role=actor_role,
                    from_status=prior_status,
                    to_status=target_status,
                    note=clean_note,
                )
            )
            self._persist()

            logger.info(
                "moderation_escalation_transition=%s",
                {
                    "case_id": case.case_id,
                    "action": action,
                    "from_status": prior_status.value,
                    "to_status": target_status.value,
                    "actor_role": actor_role.value,
                    "severity": case.severity.value,
                    "queue": case.queue.value,
                    "outcome": case.outcome.value if case.outcome else None,
                },
            )
            return case.model_copy(deep=True)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cases = list(self._cases.values())
        by_status = {s.value: 0 for s in EscalationStatus}
        by_severity = {s.value: 0 for s in EscalationSeverity if s is not EscalationSeverity.NONE}
        by_queue = {q.value: 0 for q in EscalationQueue}
        for case in cases:
            by_status[case.status.value] += 1
            if case.severity.value in by_severity:
                by_severity[case.severity.value] += 1
            by_queue[case.queue.value] += 1
        return {
            "total": len(cases),
            "durable": self._storage_path is not None,
            "by_status": by_status,
            "by_severity": by_severity,
            "by_queue": by_queue,
        }


_default_store: ModerationEscalationStore | None = None
_store_lock = threading.Lock()


def get_moderation_store() -> ModerationEscalationStore:
    """Process-wide moderation escalation store, backed by disk when MODERATION_STORE_PATH is set."""
    global _default_store
    with _store_lock:
        if _default_store is None:
            configured = os.getenv("MODERATION_STORE_PATH", "").strip()
            path = Path(configured) if configured else None
            _default_store = ModerationEscalationStore(storage_path=path)
        return _default_store


def reset_moderation_store(store: ModerationEscalationStore | None = None) -> None:
    """Swap or reset the process-wide moderation store (for tests)."""
    global _default_store
    with _store_lock:
        _default_store = store


def maybe_escalate_safety_result(
    prompt: str,
    result: SafetyResult,
    *,
    chat_id: str | None = None,
    store: ModerationEscalationStore | None = None,
) -> EscalationCase | None:
    """Hook for SafetyPipeline outcomes; escalates high-risk events without storing prompt text."""
    target_store = store or get_moderation_store()
    return target_store.create_from_safety_event(
        prompt=prompt,
        category_id=result.category_id,
        action=result.action,
        confidence=result.confidence,
        stages_fired=result.stages_fired,
        chat_id=chat_id,
    )
