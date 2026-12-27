# Content Moderation Escalation and Reviewer Workflow

This document defines the production contract, threat model, abuse cases,
configuration, observability, data handling, and rollback plan for the content
moderation escalation and reviewer workflow (`[PROD-AUDIT AI-033]`, `#809`).

## Owner

- **Owner**: `deenbridge-ai-safety`

## Production contract

### Deterministic escalation routing

Every outcome produced by `SafetyPipeline` (or input-gate refusal in
`/chat/stream`) is evaluated by `safety.route_escalation(...)`:

| Trigger | Severity | Target queue | Target SLA |
| --- | --- | --- | --- |
| Post-generation `policy_violation_replaced` in `stages_fired` | `critical` | `trust_and_safety` | 15 minutes |
| `DB-SAFE-004` (`harmful_intent_religious_framing`) refusal | `critical` | `trust_and_safety` | 15 minutes |
| `classifier_failed` fail-closed event | `high` | `moderation_triage` | 4 hours |
| `DB-SAFE-002` (`sectarian_provocation`) or `DB-SAFE-003` (`scholar_impersonation`) refusal | `high` | `moderation_triage` | 4 hours |
| `DB-SAFE-005` (`disrespectful_scholarly_discourse`) refusal | `medium` | `scholar_review` | 24 hours |
| `DB-SAFE-001` (`high_stakes_personal_ruling`) `allow_with_guidance` with confidence `< 0.75` | `medium` | `scholar_review` | 24 hours |
| Ordinary `allow` or high-confidence `allow_with_guidance` | `none` | *(not escalated)* | N/A |

Escalation persistence is **best-effort relative to user response**: if storage
fails, a redacted warning is logged and the underlying safety refusal is NEVER
weakened or bypassed.

### Reviewer workflow state machine

```
OPEN ──▶ TRIAGED ──▶ ESCALATED ──▶ TRIAGED
  │          │           │
  └──────────┴───────────┴──▶ RESOLVED (terminal, immutable)
```

- `OPEN`: newly created escalation awaiting triage.
- `TRIAGED`: claimed by a reviewer (`assigned_to` recorded).
- `ESCALATED`: transferred to another queue (e.g., `trust_and_safety` or
  `scholar_review`), optionally elevating severity and tightening SLA.
- `RESOLVED`: terminal outcome (`uphold_refusal`, `false_positive`,
  `policy_update_needed`, or `reported_to_safety`) with mandatory non-empty
  rationale note. Re-opening, re-triaging, or overwriting a `RESOLVED` case is
  rejected with `409 Conflict`.

Every transition appends an immutable `AuditEntry` recording timestamp, action,
sanitized `actor_id`, server-derived `actor_role`, prior status, new status, and
redacted note.

## Threat model and abuse cases

| Threat / Abuse Case | Mitigation | Verification |
| --- | --- | --- |
| **Unauthenticated queue access / misconfigured deployment** | Closed by default: returns `503` when no moderation tokens are configured; returns `401` on missing/invalid `X-Moderation-Token` using constant-time `secrets.compare_digest` over UTF-8 bytes. | `TestAuthAndBoundaryBypass` |
| **Role spoofing / privilege escalation** | Reviewer role (`moderator`, `scholar`, `trust_safety`) is derived strictly from the server-configured token. Client-supplied role headers or payload fields are ignored. Only `trust_safety` can resolve `critical` / `trust_and_safety` cases; `scholar` cannot resolve `moderation_triage` cases (`403 Forbidden`). | `TestAuthAndBoundaryBypass` |
| **Audit-trail tampering / verdict overwrite** | `RESOLVED` is a strict terminal state; any attempt to re-triage, re-escalate, or re-resolve fails with `409 Conflict`. | `TestWorkflowStateMachine` |
| **PII or secret leakage in logs, store, or API responses** | Full user prompts are NEVER persisted or logged; only a 16-hex truncated SHA-256 `prompt_fingerprint` is stored. Reviewer notes and actor IDs are scrubbed for emails, phone numbers, Bearer tokens, private keys, and API keys before persistence and logging. Auth errors never echo tokens. | `TestRedactionAndNoLeakage` |
| **Safety bypass via escalation store error** | Escalation hook runs inside a fail-safe wrapper after safety enforcement so storage errors cannot disable safety refusals. | `TestPipelineIntegration` |

## Configuration

| Environment variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `MODERATION_TRUST_SAFETY_TOKEN` | At least one token to enable API | `""` (closed) | Grants `trust_safety` role (can resolve `critical` cases) |
| `MODERATION_REVIEW_TOKEN` | At least one token to enable API | `""` (closed) | Grants `moderator` role (triage/escalate/resolve `medium` & `high`) |
| `MODERATION_SCHOLAR_TOKEN` | Optional | `""` (closed) | Grants `scholar` role (`scholar_review` queue) |
| `MODERATION_STORE_PATH` | Optional | `""` (in-memory) | Path for atomic JSON persistence (e.g. `data/review/moderation_escalations.json`) |

## Observability and data handling

- Structured log events (`moderation_escalation_created`,
  `moderation_escalation_transition`) record `case_id`, `policy_id`, `severity`,
  `queue`, `sla_minutes`, `reason`, `prompt_fingerprint`, `actor_role`, and
  status transition — never raw user prompts, emails, phone numbers, or tokens.
- `GET /moderation/escalations/stats` exposes queue depth by `status`,
  `severity`, and `queue`, plus `durable: true|false`, behind reviewer auth.

## Deployment and rollback

- **Deployment**: Zero breaking changes to existing `/chat`, `/chat/stream`, or
  `/review/*` endpoints. Moderation routes remain closed (`503`) until at least
  one `MODERATION_*_TOKEN` is provisioned in deployment secrets.
- **Rollback**: Unset `MODERATION_*_TOKEN` environment variables to immediately
  close the moderation routes (`503`), or revert this PR cleanly with zero
  schema migrations or impact on `SafetyPipeline` enforcement.
