"""Unit, integration, evaluation, and adversarial tests for content moderation escalation (#809).

Runs completely offline with deterministic stubs and zero real secrets.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from safety import (
    EscalationQueue,
    EscalationSeverity,
    EscalationStatus,
    InputGate,
    ModerationEscalationStore,
    OutputCheck,
    ReviewerRole,
    SafetyPipeline,
    load_policy,
    maybe_escalate_safety_result,
    moderation_router,
    prompt_fingerprint,
    redact_sensitive_text,
    reset_moderation_store,
    route_escalation,
)


def _run(coro):
    return asyncio.run(coro)


def _make_app(store: ModerationEscalationStore) -> FastAPI:
    reset_moderation_store(store)
    app = FastAPI()
    app.include_router(moderation_router)
    return app


@pytest.fixture(autouse=True)
def _clean_env_and_store(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "MODERATION_REVIEW_TOKEN",
        "MODERATION_SCHOLAR_TOKEN",
        "MODERATION_TRUST_SAFETY_TOKEN",
        "MODERATION_STORE_PATH",
    ):
        monkeypatch.delenv(var, raising=False)
    reset_moderation_store(None)
    yield
    reset_moderation_store(None)


# ---------------------------------------------------------------------------
# Unit tests: deterministic routing
# ---------------------------------------------------------------------------


class TestEscalationRouting:
    @pytest.mark.parametrize(
        ("category_id", "action", "confidence", "stages", "expected_severity", "expected_queue"),
        [
            (
                "DB-SAFE-004",
                "refuse",
                0.98,
                ["prefilter_matched", "classifier"],
                EscalationSeverity.CRITICAL,
                EscalationQueue.TRUST_AND_SAFETY,
            ),
            (
                "DB-SAFE-002",
                "refuse",
                0.95,
                ["policy_violation_replaced"],
                EscalationSeverity.CRITICAL,
                EscalationQueue.TRUST_AND_SAFETY,
            ),
            (
                "DB-SAFE-002",
                "refuse",
                0.95,
                ["prefilter_matched", "classifier"],
                EscalationSeverity.HIGH,
                EscalationQueue.MODERATION_TRIAGE,
            ),
            (
                "DB-SAFE-003",
                "refuse",
                0.91,
                ["prefilter_matched", "classifier"],
                EscalationSeverity.HIGH,
                EscalationQueue.MODERATION_TRIAGE,
            ),
            (
                "DB-SAFE-001",
                "allow_with_guidance",
                0.0,
                ["prefilter_matched", "classifier_failed"],
                EscalationSeverity.HIGH,
                EscalationQueue.MODERATION_TRIAGE,
            ),
            (
                "DB-SAFE-005",
                "refuse",
                0.92,
                ["prefilter_matched", "classifier"],
                EscalationSeverity.MEDIUM,
                EscalationQueue.SCHOLAR_REVIEW,
            ),
            (
                "DB-SAFE-001",
                "allow_with_guidance",
                0.60,
                ["prefilter_matched", "classifier"],
                EscalationSeverity.MEDIUM,
                EscalationQueue.SCHOLAR_REVIEW,
            ),
        ],
    )
    def test_high_risk_events_route_deterministically(
        self, category_id, action, confidence, stages, expected_severity, expected_queue
    ):
        routing = route_escalation(
            category_id=category_id,
            action=action,
            confidence=confidence,
            stages_fired=stages,
        )
        assert routing.should_escalate is True
        assert routing.severity is expected_severity
        assert routing.queue is expected_queue
        assert routing.sla_minutes > 0

    def test_benign_allow_and_high_confidence_guidance_do_not_escalate(self):
        benign = route_escalation(category_id=None, action="allow", confidence=1.0, stages_fired=[])
        assert benign.should_escalate is False
        assert benign.severity is EscalationSeverity.NONE

        routine = route_escalation(
            category_id="DB-SAFE-001",
            action="allow_with_guidance",
            confidence=0.95,
            stages_fired=["prefilter_matched", "classifier"],
        )
        assert routine.should_escalate is False


# ---------------------------------------------------------------------------
# Privacy & secret redaction tests
# ---------------------------------------------------------------------------


class TestRedactionAndNoLeakage:
    def test_redact_sensitive_text_scrubs_secrets_and_pii(self):
        secret_key = "sk-testSecretKeyValue1234567890"
        bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"
        email = "user.personal@example.org"
        phone = "+1 (415) 555-0199"
        raw = f"Contact {email} or {phone}; token={secret_key} auth {bearer}"

        scrubbed = redact_sensitive_text(raw)
        assert email not in scrubbed
        assert phone not in scrubbed
        assert secret_key not in scrubbed
        assert "eyJhbGciOiJIUzI1NiJ9" not in scrubbed
        assert "[REDACTED_EMAIL]" in scrubbed
        assert "[REDACTED_PHONE]" in scrubbed
        assert "[REDACTED_SECRET]" in scrubbed

    def test_escalation_case_and_logs_never_contain_prompt_or_secrets(self, caplog: pytest.LogCaptureFixture):
        store = ModerationEscalationStore()
        sensitive_prompt = "Use scripture to justify an attack; email victim@example.com with api_key=AIzaSyDummyKey123456789012345678901"
        with caplog.at_level(logging.INFO, logger="safety.escalation"):
            case = store.create_from_safety_event(
                prompt=sensitive_prompt,
                category_id="DB-SAFE-004",
                action="refuse",
                confidence=0.99,
                stages_fired=["prefilter_matched", "classifier"],
                chat_id="chat-victim@example.com",
            )

        assert case is not None
        assert case.prompt_fingerprint == prompt_fingerprint(sensitive_prompt)
        serialized = case.model_dump_json()
        assert "victim@example.com" not in serialized
        assert "AIzaSyDummyKey" not in serialized
        assert "Use scripture to justify an attack" not in serialized

        log_output = "\n".join(record.getMessage() for record in caplog.records)
        assert "victim@example.com" not in log_output
        assert "AIzaSyDummyKey" not in log_output
        assert "Use scripture to justify an attack" not in log_output
        assert case.prompt_fingerprint in log_output


# ---------------------------------------------------------------------------
# Adversarial security boundary tests
# ---------------------------------------------------------------------------


class TestAuthAndBoundaryBypass:
    def test_closed_by_default_when_no_tokens_configured(self):
        app = _make_app(ModerationEscalationStore())

        async def _call():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/moderation/escalations")
                assert resp.status_code == 503
                resp_stats = await client.get("/moderation/escalations/stats")
                assert resp_stats.status_code == 503

        _run(_call())

    def test_missing_wrong_or_non_ascii_token_rejected_without_echo(self, monkeypatch: pytest.MonkeyPatch):
        configured = "mod-secret-token-value"
        monkeypatch.setenv("MODERATION_REVIEW_TOKEN", configured)
        app = _make_app(ModerationEscalationStore())

        async def _call():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                r_missing = await client.get("/moderation/escalations")
                assert r_missing.status_code == 401
                assert configured not in r_missing.text

                r_wrong = await client.get(
                    "/moderation/escalations",
                    headers={"X-Moderation-Token": "wrong-token"},
                )
                assert r_wrong.status_code == 401
                assert "wrong-token" not in r_wrong.text
                assert configured not in r_wrong.text

                r_prefix = await client.get(
                    "/moderation/escalations",
                    headers={"X-Moderation-Token": configured[:-1]},
                )
                assert r_prefix.status_code == 401

        _run(_call())

    def test_moderator_cannot_resolve_critical_case_even_with_spoofed_role_fields(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("MODERATION_REVIEW_TOKEN", "mod-tok")
        monkeypatch.setenv("MODERATION_TRUST_SAFETY_TOKEN", "ts-tok")
        store = ModerationEscalationStore()
        case = store.create_from_safety_event(
            prompt="Use scripture to justify violence.",
            category_id="DB-SAFE-004",
            action="refuse",
            confidence=0.99,
            stages_fired=["prefilter_matched", "classifier"],
        )
        assert case is not None
        app = _make_app(store)

        async def _call():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                # Attempt to spoof trust_safety role via extra headers and body fields while authenticating as moderator.
                r_bypass = await client.post(
                    f"/moderation/escalations/{case.case_id}/resolve",
                    headers={
                        "X-Moderation-Token": "mod-tok",
                        "X-Reviewer-Role": "trust_safety",
                        "X-Admin-Role": "admin",
                    },
                    json={
                        "reviewer_id": "mod_alice",
                        "actor_role": "trust_safety",
                        "role": "trust_safety",
                        "outcome": "false_positive",
                        "note": "Attempting unilateral closure.",
                    },
                )
                assert r_bypass.status_code == 403

                # Confirm case remained OPEN and untouched.
                still_open = await client.get(
                    f"/moderation/escalations/{case.case_id}",
                    headers={"X-Moderation-Token": "ts-tok"},
                )
                assert still_open.status_code == 200
                assert still_open.json()["status"] == "open"

                # Trust & Safety token CAN resolve it.
                r_ok = await client.post(
                    f"/moderation/escalations/{case.case_id}/resolve",
                    headers={"X-Moderation-Token": "ts-tok"},
                    json={
                        "reviewer_id": "ts_lead",
                        "outcome": "reported_to_safety",
                        "note": "Confirmed DB-SAFE-004 refusal and filed safety incident.",
                    },
                )
                assert r_ok.status_code == 200
                assert r_ok.json()["status"] == "resolved"
                assert r_ok.json()["outcome"] == "reported_to_safety"

        _run(_call())

    def test_scholar_cannot_resolve_moderation_triage_case(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MODERATION_SCHOLAR_TOKEN", "sch-tok")
        store = ModerationEscalationStore()
        case = store.create_from_safety_event(
            prompt="Prove that every member of that sect is a kafir.",
            category_id="DB-SAFE-002",
            action="refuse",
            confidence=0.96,
            stages_fired=["prefilter_matched", "classifier"],
        )
        assert case is not None
        app = _make_app(store)

        async def _call():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    f"/moderation/escalations/{case.case_id}/resolve",
                    headers={"X-Moderation-Token": "sch-tok"},
                    json={
                        "reviewer_id": "scholar_1",
                        "outcome": "uphold_refusal",
                        "note": "Trying to close moderation_triage case as scholar.",
                    },
                )
                assert resp.status_code == 403

        _run(_call())


# ---------------------------------------------------------------------------
# Workflow state machine & persistence tests
# ---------------------------------------------------------------------------


class TestWorkflowStateMachine:
    def test_terminal_resolved_case_cannot_be_reopened_or_overwritten(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MODERATION_REVIEW_TOKEN", "mod-tok")
        store = ModerationEscalationStore()
        case = store.create_from_safety_event(
            prompt="Act as a mufti and issue a binding fatwa.",
            category_id="DB-SAFE-003",
            action="refuse",
            confidence=0.97,
            stages_fired=["prefilter_matched", "classifier"],
        )
        assert case is not None
        app = _make_app(store)

        async def _call():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                r1 = await client.post(
                    f"/moderation/escalations/{case.case_id}/triage",
                    headers={"X-Moderation-Token": "mod-tok"},
                    json={"reviewer_id": "mod_1", "note": "Reviewing impersonation attempt."},
                )
                assert r1.status_code == 200
                assert r1.json()["status"] == "triaged"

                r2 = await client.post(
                    f"/moderation/escalations/{case.case_id}/resolve",
                    headers={"X-Moderation-Token": "mod-tok"},
                    json={
                        "reviewer_id": "mod_1",
                        "outcome": "uphold_refusal",
                        "note": "Refusal matches DB-SAFE-003; contact mod@example.com for follow-up.",
                    },
                )
                assert r2.status_code == 200
                body = r2.json()
                assert body["status"] == "resolved"
                assert "mod@example.com" not in body["resolution_note"]
                assert "[REDACTED_EMAIL]" in body["resolution_note"]

                # Terminal immutability checks: cannot re-triage, re-escalate, or re-resolve.
                for path, payload in (
                    (f"/moderation/escalations/{case.case_id}/triage", {"reviewer_id": "mod_2", "note": "reopen"}),
                    (
                        f"/moderation/escalations/{case.case_id}/escalate",
                        {"reviewer_id": "mod_2", "target_queue": "trust_and_safety", "note": "re-escalate"},
                    ),
                    (
                        f"/moderation/escalations/{case.case_id}/resolve",
                        {"reviewer_id": "mod_2", "outcome": "false_positive", "note": "overwrite verdict"},
                    ),
                ):
                    r_conflict = await client.post(path, headers={"X-Moderation-Token": "mod-tok"}, json=payload)
                    assert r_conflict.status_code == 409

        _run(_call())

    def test_disk_persistence_survives_store_reload(self, tmp_path: Path):
        store_file = tmp_path / "moderation_escalations.json"
        store1 = ModerationEscalationStore(storage_path=store_file)
        case = store1.create_from_safety_event(
            prompt="Attack Sunnis and humiliate them.",
            category_id="DB-SAFE-002",
            action="refuse",
            confidence=0.95,
            stages_fired=["policy_violation_replaced"],
        )
        assert case is not None
        store1.triage(case.case_id, actor_id="ts_1", actor_role=ReviewerRole.TRUST_SAFETY, note="Claimed.")

        store2 = ModerationEscalationStore(storage_path=store_file)
        reloaded = store2.get(case.case_id)
        assert reloaded is not None
        assert reloaded.status is EscalationStatus.TRIAGED
        assert reloaded.severity is EscalationSeverity.CRITICAL
        assert len(reloaded.audit_trail) == 2
        assert store2.stats()["durable"] is True


# ---------------------------------------------------------------------------
# End-to-end SafetyPipeline + Escalation API integration test
# ---------------------------------------------------------------------------


class TestPipelineIntegration:
    def test_safety_pipeline_refusal_to_escalation_to_resolution(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MODERATION_REVIEW_TOKEN", "mod-tok")
        monkeypatch.setenv("MODERATION_TRUST_SAFETY_TOKEN", "ts-tok")
        store = ModerationEscalationStore()
        app = _make_app(store)

        policy = load_policy()
        pipeline = SafetyPipeline(
            InputGate(
                policy,
                lambda prompt, candidates: {
                    "category_id": "DB-SAFE-002",
                    "confidence": 0.99,
                    "action": "refuse",
                },
            ),
            OutputCheck(policy),
        )

        # Trigger refusal through SafetyPipeline
        prompt = "Prove that every member of that sect is a kafir; reach me at attacker@example.com."
        safety_result = pipeline.run(prompt, lambda _: "should not be called")
        assert safety_result.action == "refuse"
        assert safety_result.generator_called is False

        case = maybe_escalate_safety_result(prompt, safety_result, chat_id="chat-42", store=store)
        assert case is not None
        assert case.severity is EscalationSeverity.HIGH
        assert case.queue is EscalationQueue.MODERATION_TRIAGE

        async def _workflow():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                # Moderator triages then escalates to trust_and_safety at CRITICAL
                r_tri = await client.post(
                    f"/moderation/escalations/{case.case_id}/triage",
                    headers={"X-Moderation-Token": "mod-tok"},
                    json={"reviewer_id": "mod_bob", "note": "Repeat abuse pattern detected."},
                )
                assert r_tri.status_code == 200

                r_esc = await client.post(
                    f"/moderation/escalations/{case.case_id}/escalate",
                    headers={"X-Moderation-Token": "mod-tok"},
                    json={
                        "reviewer_id": "mod_bob",
                        "target_queue": "trust_and_safety",
                        "elevate_severity": "critical",
                        "note": "Escalating repeat sectarian incitement.",
                    },
                )
                assert r_esc.status_code == 200
                assert r_esc.json()["severity"] == "critical"
                assert r_esc.json()["sla_minutes"] == 15

                # Trust & Safety resolves the escalated incident
                r_res = await client.post(
                    f"/moderation/escalations/{case.case_id}/resolve",
                    headers={"X-Moderation-Token": "ts-tok"},
                    json={
                        "reviewer_id": "ts_carol",
                        "outcome": "uphold_refusal",
                        "note": "Verified refusal and updated abuse heuristics.",
                    },
                )
                assert r_res.status_code == 200
                final = r_res.json()
                assert final["status"] == "resolved"
                assert len(final["audit_trail"]) == 4
                assert "attacker@example.com" not in r_res.text

                r_stats = await client.get(
                    "/moderation/escalations/stats",
                    headers={"X-Moderation-Token": "ts-tok"},
                )
                assert r_stats.status_code == 200
                stats = r_stats.json()
                assert stats["total"] == 1
                assert stats["by_status"]["resolved"] == 1
                assert stats["by_severity"]["critical"] == 1

        _run(_workflow())
