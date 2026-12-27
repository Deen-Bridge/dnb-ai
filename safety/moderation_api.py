"""Authenticated FastAPI routes for the content moderation escalation workflow.

Security boundary ([PROD-AUDIT AI-033]):
- **Closed by default**: when none of ``MODERATION_REVIEW_TOKEN``,
  ``MODERATION_SCHOLAR_TOKEN``, or ``MODERATION_TRUST_SAFETY_TOKEN`` are set,
  every endpoint fails closed with ``503 Service Unavailable``.
- **Constant-time token verification**: tokens are compared as UTF-8 bytes via
  ``secrets.compare_digest``.
- **Server-derived role authority**: reviewer role is derived exclusively from
  which configured token matched; any client-supplied role claim is ignored.
- **No PII or secrets in responses or errors**: all cases store only prompt
  fingerprints and redacted notes; auth failures never echo tokens.
"""

from __future__ import annotations

import os
import secrets
from typing import Any

from fastapi import APIRouter, Depends, Header, Query
from pydantic import BaseModel, Field

from errors import APIException

from .escalation import (
    EscalationCase,
    EscalationNotFoundError,
    EscalationQueue,
    EscalationSeverity,
    EscalationStatus,
    InvalidTransitionError,
    ModerationEscalationStore,
    ModerationOutcome,
    ReviewerRole,
    UnauthorizedResolutionError,
    get_moderation_store,
)

router = APIRouter(prefix="/moderation/escalations", tags=["content-moderation"])


def _configured_role_tokens() -> list[tuple[ReviewerRole, str]]:
    """Return configured (role, token) pairs ordered highest-authority first."""
    candidates = [
        (ReviewerRole.TRUST_SAFETY, os.getenv("MODERATION_TRUST_SAFETY_TOKEN", "").strip()),
        (ReviewerRole.MODERATOR, os.getenv("MODERATION_REVIEW_TOKEN", "").strip()),
        (ReviewerRole.SCHOLAR, os.getenv("MODERATION_SCHOLAR_TOKEN", "").strip()),
    ]
    return [(role, token) for role, token in candidates if token]


def require_moderation_role(
    x_moderation_token: str | None = Header(None, alias="X-Moderation-Token"),
) -> ReviewerRole:
    """Authenticate caller and derive ReviewerRole exclusively from server-side token config."""
    configured = _configured_role_tokens()
    if not configured:
        raise APIException(
            status_code=503,
            detail="Content moderation escalation endpoints are disabled because no moderation tokens are configured.",
            hint="Configure MODERATION_REVIEW_TOKEN and/or MODERATION_TRUST_SAFETY_TOKEN in server environment.",
        )

    presented = (x_moderation_token or "").encode("utf-8")
    if not presented:
        raise APIException(
            status_code=401,
            detail="Missing X-Moderation-Token header.",
            hint="Provide a valid moderation reviewer token via the X-Moderation-Token header.",
        )

    matched_role: ReviewerRole | None = None
    for role, expected in configured:
        if secrets.compare_digest(presented, expected.encode("utf-8")) and matched_role is None:
            matched_role = role

    if matched_role is None:
        raise APIException(
            status_code=401,
            detail="Invalid moderation reviewer token.",
            hint="Verify your X-Moderation-Token value and reviewer permissions.",
        )
    return matched_role


def get_store_dependency() -> ModerationEscalationStore:
    return get_moderation_store()


class TriageRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=1, max_length=80)
    note: str = Field("", max_length=1000)


class EscalateRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=1, max_length=80)
    target_queue: EscalationQueue
    elevate_severity: EscalationSeverity | None = None
    note: str = Field("", max_length=1000)


class ResolveRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=1, max_length=80)
    outcome: ModerationOutcome
    note: str = Field(..., min_length=1, max_length=1000)


class EscalationListResponse(BaseModel):
    count: int
    items: list[EscalationCase]


@router.get("/stats")
async def escalation_stats(
    _role: ReviewerRole = Depends(require_moderation_role),
    store: ModerationEscalationStore = Depends(get_store_dependency),
) -> dict[str, Any]:
    """Queue counts by status, severity, and target queue (no prompt content)."""
    return store.stats()


@router.get("", response_model=EscalationListResponse)
async def list_escalations(
    status: EscalationStatus | None = Query(None),
    severity: EscalationSeverity | None = Query(None),
    queue: EscalationQueue | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    _role: ReviewerRole = Depends(require_moderation_role),
    store: ModerationEscalationStore = Depends(get_store_dependency),
) -> EscalationListResponse:
    """List redacted moderation escalation cases ordered by severity then age."""
    items = store.list_cases(status=status, severity=severity, queue=queue, limit=limit)
    return EscalationListResponse(count=len(items), items=items)


@router.get("/{case_id}", response_model=EscalationCase)
async def get_escalation(
    case_id: str,
    _role: ReviewerRole = Depends(require_moderation_role),
    store: ModerationEscalationStore = Depends(get_store_dependency),
) -> EscalationCase:
    """Inspect a single redacted escalation case and its audit trail."""
    case = store.get(case_id)
    if case is None:
        raise APIException(
            status_code=404,
            detail=f"No moderation escalation case '{case_id}'.",
            hint="Use GET /moderation/escalations to inspect active case IDs.",
        )
    return case


@router.post("/{case_id}/triage", response_model=EscalationCase)
async def triage_escalation(
    case_id: str,
    payload: TriageRequest,
    role: ReviewerRole = Depends(require_moderation_role),
    store: ModerationEscalationStore = Depends(get_store_dependency),
) -> EscalationCase:
    """Claim an open or escalated case for review."""
    try:
        return store.triage(case_id, actor_id=payload.reviewer_id, actor_role=role, note=payload.note)
    except EscalationNotFoundError as exc:
        raise APIException(status_code=404, detail=str(exc), hint="Verify the case_id.") from exc
    except InvalidTransitionError as exc:
        raise APIException(
            status_code=409,
            detail=str(exc),
            hint="Only open or escalated cases can be triaged.",
        ) from exc


@router.post("/{case_id}/escalate", response_model=EscalationCase)
async def escalate_case(
    case_id: str,
    payload: EscalateRequest,
    role: ReviewerRole = Depends(require_moderation_role),
    store: ModerationEscalationStore = Depends(get_store_dependency),
) -> EscalationCase:
    """Escalate an active case to a higher queue (e.g. trust_and_safety or scholar_review)."""
    try:
        return store.escalate(
            case_id,
            target_queue=payload.target_queue,
            actor_id=payload.reviewer_id,
            actor_role=role,
            note=payload.note,
            elevate_severity=payload.elevate_severity,
        )
    except EscalationNotFoundError as exc:
        raise APIException(status_code=404, detail=str(exc), hint="Verify the case_id.") from exc
    except InvalidTransitionError as exc:
        raise APIException(
            status_code=409,
            detail=str(exc),
            hint="Resolved cases are immutable and cannot be re-escalated.",
        ) from exc


@router.post("/{case_id}/resolve", response_model=EscalationCase)
async def resolve_case(
    case_id: str,
    payload: ResolveRequest,
    role: ReviewerRole = Depends(require_moderation_role),
    store: ModerationEscalationStore = Depends(get_store_dependency),
) -> EscalationCase:
    """Record a terminal moderation verdict. Enforces role authority for CRITICAL cases."""
    try:
        return store.resolve(
            case_id,
            outcome=payload.outcome,
            actor_id=payload.reviewer_id,
            actor_role=role,
            note=payload.note,
        )
    except EscalationNotFoundError as exc:
        raise APIException(status_code=404, detail=str(exc), hint="Verify the case_id.") from exc
    except UnauthorizedResolutionError as exc:
        raise APIException(
            status_code=403,
            detail=str(exc),
            hint="Escalate this case to trust_and_safety using POST /moderation/escalations/{case_id}/escalate.",
        ) from exc
    except InvalidTransitionError as exc:
        raise APIException(
            status_code=409,
            detail=str(exc),
            hint="Resolved cases are terminal and cannot be decided twice.",
        ) from exc
